package neuralforge.data;

import neuralforge.math.Matrix;
import java.util.Locale;
import java.util.Random;

public class LabeledRows{

    private static final int MIN_ROWS = 10;

    private static final int MAX_FORCED_CLASSES = 100;

    private static final int RARE_CLASS = 5;

    private final CsvTable table;
    private final int targetIndex;
    private final String targetName;
    private final DataOptions options;

    private final int[] validRows;
    private final int[] labels;

    private final int[] labelByRow;
    private final String[] classNames;
    private final ColumnProfile[] profiles;
    private final TaskType task;
    private final String taskReason;
    private final boolean numericTarget;
    private final DataReport report;

    private LabeledRows(CsvTable table, int targetIndex, String targetName, DataOptions options, int[] validRows, int[] labels, int[] labelByRow,
                        String[] classNames, ColumnProfile[] profiles, TaskType task, String taskReason, boolean numericTarget, DataReport report){
        this.table = table;
        this.targetIndex = targetIndex;
        this.targetName = targetName;
        this.options = options;
        this.validRows = validRows;
        this.labels = labels;
        this.labelByRow = labelByRow;
        this.classNames = classNames;
        this.profiles = profiles;
        this.task = task;
        this.taskReason = taskReason;
        this.numericTarget = numericTarget;
        this.report = report;
    }

    public static LabeledRows of(CsvTable table, int targetColumn, DataOptions options, DataReport report){
        String[] header = table.getHeader();
        checkHeader(header);

        int columns = header.length;
        if(columns < 2){
            throw new DataFormatException("the file has only one column, but a target column and at least one feature column are needed. "
                + "If the values are separated by something unusual, check the delimiter");
        }
        int target = targetColumn < 0 ? columns + targetColumn : targetColumn;
        if(target < 0 || target >= columns){
            throw new DataFormatException("target column " + targetColumn + " does not exist, the file has " + columns + " columns");
        }
        String targetName = header[target];
        report.info("read " + table.rowCount() + " rows and " + columns + " columns, the target is '" + targetName + "'");

        int[] valid = rowsWithLabel(table, target, options, report);
        if(valid.length < MIN_ROWS){
            throw new DataFormatException("only " + valid.length + " usable row(s), at least " + MIN_ROWS + " are needed to train and test a model");
        }

        ColumnProfile[] profiles = TableProfiler.profile(table, valid, options);
        ColumnProfile targetProfile = profiles[target];

        TaskDetector.Detection detection = TaskDetector.detect(targetProfile, options.getMaxClasses());
        TaskType task = detection.getTask();
        String reason = detection.getReason();
        if(task == TaskType.REGRESSION){
            if(!options.isForcingClassification()){
                throw new DataFormatException("the target '" + targetName + "' looks like a regression target: " + reason + ". NeuralForge "
                    + "predicts classes, not numbers. If these numbers really are class codes, switch on forceClassification");
            }
            if(targetProfile.getDistinctCount() > MAX_FORCED_CLASSES){
                throw new DataFormatException("the target '" + targetName + "' has " + targetProfile.getDistinctCount()
                    + " distinct values, too many to be classes even with forceClassification (the limit is " + MAX_FORCED_CLASSES + ")");
            }
            task = TaskType.MULTICLASS_CLASSIFICATION;
            reason = "forced by the user, " + reason;
        }
        report.info("task: " + task.label() + ", " + reason);

        boolean numericTarget = targetProfile.getType() == ColumnType.NUMERIC;
        if(numericTarget && targetProfile.getUnparsableCount() > 0){
            throw DataFormatException.at(table.lineNumber(targetProfile.getFirstBadRow()), targetName, "'" + targetProfile.getFirstBadText()
                + "' is not a number, but most of the target column is. The labels must be consistent");
        }
        int n = valid.length;
        String[] labelTexts = new String[n];
        for(int i = 0; i < n; i++){
            labelTexts[i] = DataPipeline.labelText(table.get(valid[i], target), numericTarget, options);
        }
        LabelEncoder encoder = new LabelEncoder();
        encoder.fit(labelTexts);
        int[] labels = encoder.encodeAll(labelTexts);
        String[] classNames = encoder.getClasses();
        checkClasses(labels, classNames, report);

        int[] labelByRow = new int[table.rowCount()];
        java.util.Arrays.fill(labelByRow, -1);
        for(int i = 0; i < n; i++){
            labelByRow[valid[i]] = labels[i];
        }
        return new LabeledRows(table, target, targetName, options, valid, labels, labelByRow, classNames, profiles, task, reason, numericTarget, report);
    }

    public int[][] split(double testFraction, long seed){
        int n = validRows.length;

        Matrix positions = new Matrix(n, 1);
        for(int i = 0; i < n; i++){
            positions.set(i, 0, i);
        }
        Dataset shell = new Dataset(positions, labels, classNames);
        Dataset[] parts;
        try{
            parts = shell.stratifiedSplit(testFraction, new Random(seed));
        }catch(IllegalArgumentException e){
            throw new DataFormatException("the " + n + " usable rows cannot be split into training and test parts: " + e.getMessage());
        }
        return new int[][]{tableRows(parts[0]), tableRows(parts[1])};
    }

    public int labelOf(int tableRow){
        return labelByRow[tableRow];
    }

    public int[] labelsOf(int[] tableRows){
        int[] result = new int[tableRows.length];
        for(int i = 0; i < result.length; i++){
            int label = labelByRow[tableRows[i]];
            if(label < 0){
                throw new IllegalArgumentException("table row " + tableRows[i] + " has no label");
            }
            result[i] = label;
        }
        return result;
    }

    private int[] tableRows(Dataset part){
        int[] rows = new int[part.size()];
        for(int i = 0; i < rows.length; i++){
            rows[i] = validRows[(int) part.getFeatures().get(i, 0)];
        }
        return rows;
    }

    private static void checkHeader(String[] header){
        java.util.Map<String, Integer> seen = new java.util.HashMap<>();
        for(int c = 0; c < header.length; c++){
            if(header[c].isEmpty()){
                throw new DataFormatException("column " + (c + 1) + " has no name in the header row");
            }
            Integer before = seen.put(header[c], c);
            if(before != null){
                throw new DataFormatException("the header has the column name '" + header[c] + "' twice (columns " + (before + 1) + " and " + (c + 1)
                    + "). Every column needs its own name");
            }
        }
    }

    private static int[] rowsWithLabel(CsvTable table, int target, DataOptions options, DataReport report){
        int[] buffer = new int[table.rowCount()];
        int count = 0;
        int firstDroppedLine = -1;
        for(int r = 0; r < table.rowCount(); r++){
            if(options.isMissing(table.get(r, target))){
                if(firstDroppedLine < 0){
                    firstDroppedLine = table.lineNumber(r);
                }
            }else{
                buffer[count++] = r;
            }
        }
        int dropped = table.rowCount() - count;
        if(dropped > 0){
            report.warn(dropped + " row(s) have no label and were dropped (the first is on line " + firstDroppedLine + ")");
        }
        int[] rows = new int[count];
        System.arraycopy(buffer, 0, rows, 0, count);
        return rows;
    }

    private static void checkClasses(int[] labels, String[] classNames, DataReport report){
        int[] counts = new int[classNames.length];
        for(int label : labels){
            counts[label]++;
        }
        for(int c = 0; c < counts.length; c++){
            if(counts[c] == 1){
                report.warn("class '" + classNames[c] + "' has only one row, it can only be in the training part and cannot be tested");
            }else if(counts[c] < RARE_CLASS){
                report.warn("class '" + classNames[c] + "' has only " + counts[c] + " rows, results for it will be unreliable");
            }
            double share = (double) counts[c] / labels.length;
            if(share > 0.9 && classNames.length > 1){
                report.warn(String.format(Locale.US, "class '%s' makes up %.1f%% of the rows. A model that always answers '%s' would already look "
                    + "accurate, so look at the confusion matrix and not only at the accuracy", classNames[c], 100 * share, classNames[c]));
            }
        }
    }

    public CsvTable getTable(){
        return table;
    }

    public int getTargetIndex(){
        return targetIndex;
    }

    public String getTargetName(){
        return targetName;
    }

    public DataOptions getOptions(){
        return options;
    }

    public int size(){
        return validRows.length;
    }

    public String[] getClassNames(){
        return classNames.clone();
    }

    public int classCount(){
        return classNames.length;
    }

    public ColumnProfile[] getProfiles(){
        return profiles.clone();
    }

    public TaskType getTask(){
        return task;
    }

    public String getTaskReason(){
        return taskReason;
    }

    public boolean isNumericTarget(){
        return numericTarget;
    }

    public DataReport getReport(){
        return report;
    }
}

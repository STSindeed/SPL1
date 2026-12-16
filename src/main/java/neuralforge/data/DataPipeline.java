package neuralforge.data;

import neuralforge.math.Matrix;
import java.util.Locale;

public final class DataPipeline{

    private DataPipeline(){
    }

    public static PreparedData loadByName(String path, String targetName, DataOptions options){
        CsvTable table = CsvReader.readAuto(path, true);
        return prepare(table, table.columnIndex(targetName), options);
    }

    public static PreparedData loadByIndex(String path, boolean hasHeader, int targetColumn, DataOptions options){
        CsvTable table = CsvReader.readAuto(path, hasHeader);
        return prepare(table, targetColumn, options);
    }

    private static final int MIN_TRAIN_ROWS = 5;

    public static PreparedData prepare(CsvTable table, int targetColumn, DataOptions options){
        DataReport report = new DataReport();

        String[] header = table.getHeader();
        int target = targetColumn < 0 ? header.length + targetColumn : targetColumn;
        if(target >= 0 && target < header.length){
            options.checkColumns(header, header[target]);
        }

        LabeledRows labeled = LabeledRows.of(table, targetColumn, options, report);

        int[][] split = labeled.split(options.getTestFraction(), options.getSeed());
        int[] trainRows = split[0];
        int[] testRows = split[1];
        if(trainRows.length < MIN_TRAIN_ROWS){
            throw new DataFormatException(String.format(Locale.US, "a test fraction of %.2f leaves only %d of the %d usable rows for training, "
                + "at least %d are needed. Lower data.test_fraction or use more rows", options.getTestFraction(), trainRows.length,
                trainRows.length + testRows.length, MIN_TRAIN_ROWS));
        }
        report.info(String.format(Locale.US, "split into %d training and %d test rows (test fraction %.2f, seed %d)",
            trainRows.length, testRows.length, options.getTestFraction(), options.getSeed()));

        TablePreprocessor preprocessor = new TablePreprocessor(options);
        preprocessor.fit(table, trainRows, labeled.getTargetIndex(), labeled.getProfiles(), report);
        Matrix trainFeatures = preprocessor.transform(table, trainRows, report, "training rows");
        Matrix testFeatures = preprocessor.transform(table, testRows, report, "test rows");

        String[] classNames = labeled.getClassNames();
        Dataset train = new Dataset(trainFeatures, labeled.labelsOf(trainRows), classNames);
        Dataset test = new Dataset(testFeatures, labeled.labelsOf(testRows), classNames);
        return new PreparedData(train, test, preprocessor, labeled.getTask(), labeled.getTaskReason(), labeled.isNumericTarget(),
            labeled.getTargetName(), labeled.getProfiles(), report);
    }

    public static String labelText(String text, boolean numericTarget, DataOptions options){
        if(numericTarget){
            double value = NumberText.parse(text);
            if(!Double.isNaN(value) && NumberText.isWhole(value)){
                return Long.toString((long) value);
            }
        }
        return options.normalize(text);
    }
}

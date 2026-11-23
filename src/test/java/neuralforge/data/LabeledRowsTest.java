package neuralforge.data;

import neuralforge.TestData;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import static neuralforge.TestHelper.*;

public class LabeledRowsTest{

    public static void main(String[] args){
        testBasics();
        testRowsWithoutLabel();
        testSplit();
        testSplitIsStratified();
        testSplitErrors();
        testSameSplitAsThePipeline();
        testErrors();
        finish();
    }

    private static String csv(){
        StringBuilder sb = new StringBuilder("v,w,label\n");
        for(int i = 0; i < 40; i++){
            String label = i == 5 || i == 17 ? "" : (i % 4 == 0 ? "a" : (i % 4 == 1 ? "b" : "c"));
            sb.append(i).append(",").append(i % 7).append(",").append(label).append("\n");
        }
        return sb.toString();
    }

    private static CsvTable table(String text){
        return CsvReader.read(TestData.writeText(".csv", text), true);
    }

    private static LabeledRows build(){
        return LabeledRows.of(table(csv()), -1, new DataOptions(), new DataReport());
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(DataFormatException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName() + ": " + e.getMessage();
        }
        return null;
    }

    private static void testBasics(){
        DataReport report = new DataReport();
        LabeledRows rows = LabeledRows.of(table(csv()), 2, new DataOptions(), report);
        check("rows with a label", rows.size() == 38);
        check("classes", Arrays.toString(rows.getClassNames()).equals("[a, b, c]") && rows.classCount() == 3);
        check("target", rows.getTargetName().equals("label") && rows.getTargetIndex() == 2);
        check("task", rows.getTask() == TaskType.MULTICLASS_CLASSIFICATION);
        check("the labels are not numbers", !rows.isNumericTarget());
        check("a profile for every column", rows.getProfiles().length == 3);
        check("the table is kept", rows.getTable().rowCount() == 40);
        check("the report was filled", report.getMessages().size() >= 3 && rows.getReport() == report);
        check("labels of rows", rows.labelOf(0) == 0 && rows.labelOf(1) == 1 && rows.labelOf(2) == 2);

        LabeledRows last = LabeledRows.of(table(csv()), -1, new DataOptions(), new DataReport());
        check("a negative index counts from the end", last.getTargetIndex() == 2);
    }

    private static void testRowsWithoutLabel(){
        LabeledRows rows = build();
        check("a row without a label has no class", rows.labelOf(5) == -1 && rows.labelOf(17) == -1);
        check("labelsOf of rows that have one", Arrays.equals(rows.labelsOf(new int[]{0, 1, 2, 3}), new int[]{0, 1, 2, 2}));
        expectThrows("labelsOf a row without a label", () -> rows.labelsOf(new int[]{0, 5}));
    }

    private static void testSplit(){
        LabeledRows rows = build();
        int[][] split = rows.split(0.25, 7);
        int[] train = split[0];
        int[] test = split[1];

        check("all usable rows are split", train.length + test.length == 38);
        check("the test share is about a quarter", test.length >= 8 && test.length <= 11);

        Set<Integer> all = new HashSet<>();
        for(int r : train){
            all.add(r);
        }
        boolean disjoint = true;
        for(int r : test){
            disjoint &= all.add(r);
        }
        check("no row is in both parts", disjoint);
        check("rows without a label are in neither part", !all.contains(5) && !all.contains(17));
        check("together they are the usable rows", all.size() == 38);

        int[][] again = rows.split(0.25, 7);
        check("same seed, same split", Arrays.equals(split[0], again[0]) && Arrays.equals(split[1], again[1]));
        int[][] other = rows.split(0.25, 8);
        check("another seed, another split", !Arrays.equals(split[1], other[1]));
    }

    private static void testSplitStratifiedHelper(int[] labels, int classes, int[] counts){
        for(int l : labels){
            counts[l]++;
        }
    }

    private static void testSplitIsStratified(){
        LabeledRows rows = build();
        int[][] split = rows.split(0.25, 3);
        int[] trainCounts = new int[3];
        int[] testCounts = new int[3];
        testSplitStratifiedHelper(rows.labelsOf(split[0]), 3, trainCounts);
        testSplitStratifiedHelper(rows.labelsOf(split[1]), 3, testCounts);

        boolean everywhere = true;
        for(int c = 0; c < 3; c++){
            everywhere &= trainCounts[c] > 0 && testCounts[c] > 0;
        }
        check("every class is in both parts", everywhere);
        double bigShare = (double) testCounts[2] / (testCounts[0] + testCounts[1] + testCounts[2]);
        double allShare = (double) (trainCounts[2] + testCounts[2]) / 38;
        check("the class shares are kept in the test part", Math.abs(bigShare - allShare) < 0.1);
    }

    private static void testSplitErrors(){
        LabeledRows rows = build();
        expectThrows("a test fraction of 0", () -> rows.split(0.0, 1));
        expectThrows("a test fraction of 1", () -> rows.split(1.0, 1));
    }

    private static void testSameSplitAsThePipeline(){
        DataOptions options = new DataOptions().testFraction(0.25).seed(5);
        LabeledRows rows = LabeledRows.of(table(csv()), -1, options, new DataReport());
        int[][] split = rows.split(0.25, 5);
        PreparedData prepared = DataPipeline.prepare(table(csv()), -1, options);
        check("the same number of training and test rows", split[0].length == prepared.getTrain().size() && split[1].length == prepared.getTest().size());
    }

    private static void testErrors(){
        String duplicate = messageOf(() -> LabeledRows.of(table("a,b,a\n1,2,3\n"), 1, new DataOptions(), new DataReport()));
        check("duplicate header, got " + duplicate, duplicate != null && duplicate.contains("'a' twice"));

        String one = messageOf(() -> LabeledRows.of(table("a\n1\n2\n"), 0, new DataOptions(), new DataReport()));
        check("one column", one != null && one.contains("only one column"));

        String few = messageOf(() -> LabeledRows.of(table("v,label\n1,a\n2,b\n"), -1, new DataOptions(), new DataReport()));
        check("too few rows, got " + few, few != null && few.contains("only 2 usable row(s)"));

        String outside = messageOf(() -> LabeledRows.of(table(csv()), 7, new DataOptions(), new DataReport()));
        check("target outside, got " + outside, outside != null && outside.contains("does not exist"));
    }
}

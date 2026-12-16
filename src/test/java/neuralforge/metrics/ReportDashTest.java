package neuralforge.metrics;

import static neuralforge.TestHelper.*;

public class ReportDashTest{

    public static void main(String[] args){
        testClassWithoutSupport();
        testClassNeverPredicted();
        testNormalTableHasNoDashes();
        testMacroAverageIgnoresClassWithoutSupport();
        finish();
    }

    private static String[] names = {"a", "b", "c"};

    private static String row(String report, String name){
        for(String line : report.split("\n")){
            if(line.startsWith(name + " ")){
                return line;
            }
        }
        return "";
    }

    private static void testClassWithoutSupport(){
        ConfusionMatrix matrix = ConfusionMatrix.of(new int[]{0, 0, 1, 1}, new int[]{0, 1, 1, 1}, 3);
        String report = matrix.report(names);
        String line = row(report, "c");
        check("a class without rows has dashes", line.contains("-") && !line.contains("0.000"));
        check("its support is still written as 0", line.trim().endsWith("0"));
    }

    private static void testClassNeverPredicted(){
        ConfusionMatrix matrix = ConfusionMatrix.of(new int[]{0, 0, 1, 1}, new int[]{0, 0, 0, 0}, 2);
        String line = row(matrix.report(new String[]{"a", "b"}), "b");
        String[] cells = line.trim().split("\\s+");
        check("precision is a dash", cells[1].equals("-"));
        check("recall is a real zero", cells[2].equals("0.000"));
        check("f1 is a dash, it needs both", cells[3].equals("-"));
    }

    private static void testNormalTableHasNoDashes(){
        ConfusionMatrix matrix = ConfusionMatrix.of(new int[]{0, 1, 2, 0, 1, 2}, new int[]{0, 1, 2, 1, 1, 2}, 3);
        String report = matrix.report(names);
        boolean dash = false;
        for(String line : report.split("\n")){
            if(line.startsWith("a ") || line.startsWith("b ") || line.startsWith("c ")){
                dash |= line.contains(" - ");
            }
        }
        check("a table where every class occurs and is predicted has no dashes", !dash);
        check("the numbers are still there", row(report, "a").contains("1.000") && row(report, "a").contains("0.500"));
    }

    private static void testMacroAverageIgnoresClassWithoutSupport(){
        ConfusionMatrix matrix = ConfusionMatrix.of(new int[]{0, 0, 1, 1}, new int[]{0, 0, 1, 1}, 3);
        check("macro f1 over the classes that occur", near(matrix.macroF1(), 1.0, 1e-12));
        check("precision() of an unpredicted class is still 0", matrix.precision(2) == 0.0);
    }
}

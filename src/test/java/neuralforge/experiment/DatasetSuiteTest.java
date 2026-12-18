package neuralforge.experiment;

import neuralforge.TestCsv;
import neuralforge.cli.Cli;
import java.io.File;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import static neuralforge.TestHelper.*;

public class DatasetSuiteTest{

    public static void main(String[] args){
        testTheRealSuite();
        testTableAndCsv();
        testFailingDataSetDoesNotStopTheOthers();
        testErrors();
        testSuiteCommand();
        finish();
    }

    private static Map<String, Double> floors(){
        Map<String, Double> floors = new HashMap<>();
        floors.put("iris", 0.86);
        floors.put("wine", 0.88);
        floors.put("breast_cancer", 0.90);
        floors.put("digits8x8", 0.94);
        floors.put("moons", 0.95);
        floors.put("circles", 0.95);
        floors.put("penguins", 0.97);
        floors.put("titanic", 0.75);
        floors.put("messy_customers", 0.70);
        return floors;
    }

    private static void testTheRealSuite(){
        if(!new File("configs/suite").isDirectory()){
            System.out.println("configs/suite not found, the real suite is not run (start the tests from the project folder)");
            return;
        }
        Path models = TestCsv.tempDir();
        List<DatasetSuite.Entry> entries = DatasetSuite.run("configs/suite", models.toString(), null);

        Map<String, Double> floors = floors();
        check("all " + floors.size() + " data sets are in the suite", entries.size() == floors.size());

        for(DatasetSuite.Entry entry : entries){
            check(entry.getName() + " did not fail" + (entry.failed() ? ": " + entry.getError() : ""), !entry.failed());
            if(entry.failed()){
                continue;
            }
            Double floor = floors.get(entry.getName());
            check(entry.getName() + " is a known data set", floor != null);
            if(floor == null){
                continue;
            }
            check(String.format("%s reaches %.0f%% (got %.1f%%)", entry.getName(), 100 * floor, 100 * entry.getAccuracy()), entry.getAccuracy() >= floor);
            check(String.format("%s beats the baseline of %.1f%% by 5 points (got %.1f%%)", entry.getName(), 100 * entry.getBaseline(), 100 * entry.getAccuracy()),
                entry.gainOverBaseline() >= 5.0);
            check(entry.getName() + " has a macro F1 that matches (" + String.format("%.3f", entry.getMacroF1()) + ")", entry.getMacroF1() > 0.6);
        }

        boolean manyColumns = false;
        boolean manyClasses = false;
        boolean fewColumns = false;
        for(DatasetSuite.Entry entry : entries){
            manyColumns |= entry.getFeatures() >= 50;
            manyClasses |= entry.getClasses() >= 10;
            fewColumns |= entry.getFeatures() == 2;
        }
        check("the suite has a data set with 50 or more columns", manyColumns);
        check("the suite has a data set with 10 classes", manyClasses);
        check("the suite has a data set with only 2 columns", fewColumns);
    }

    private static String tinyFolder(boolean withBrokenOne){
        Path dir = TestCsv.tempDir();
        String data = TestCsv.write(dir, "d.csv", TestCsv.learnable(150, 4));
        TestCsv.write(dir, "good.cfg", "[data]\nfile = " + data + "\ntarget = label\n[model]\nhidden = 8\n[train]\nepochs = 40\n");
        if(withBrokenOne){
            TestCsv.write(dir, "broken.cfg", "[data]\nfile = " + dir.resolve("nothere.csv") + "\ntarget = label\n");
        }
        TestCsv.write(dir, "notes.txt", "not a config");
        return dir.toString();
    }

    private static void testTableAndCsv(){
        String folder = tinyFolder(false);
        Path out = TestCsv.tempDir();
        List<DatasetSuite.Entry> entries = DatasetSuite.run(folder, out.toString(), null);
        check("only .cfg files are used", entries.size() == 1 && entries.get(0).getName().equals("good"));

        DatasetSuite.Entry entry = entries.get(0);
        check("rows are counted (train and test)", entry.getRows() > 100 && entry.getRows() <= 150);
        check("features and classes are counted", entry.getFeatures() >= 2 && entry.getClasses() == 2);
        check("the baseline is the share of the biggest class", entry.getBaseline() >= 0.5 && entry.getBaseline() < 1.0);
        check("epochs are counted", entry.getEpochs() == 40);
        check("the model of the run was saved in the model folder", new File(out.toString(), "good.nfm").isFile() && new File(out.toString(), "good.nfp").isFile());

        String table = DatasetSuite.format(entries);
        check("the table has a header and a line for the data set", table.contains("dataset") && table.contains("macro f1") && table.contains("good"));
        check("the table has a summary line", table.contains("1 data sets, "));

        String csv = out.resolve("suite.csv").toString();
        DatasetSuite.saveCsv(entries, csv);
        String text = TestCsv.read(csv);
        check("the CSV has a header", text.startsWith("dataset,rows,features,classes,baseline,accuracy,macro_f1,epochs,seconds,error"));
        check("the CSV has the data set", text.contains("\ngood,"));
    }

    private static void testFailingDataSetDoesNotStopTheOthers(){
        String folder = tinyFolder(true);
        List<DatasetSuite.Entry> entries = DatasetSuite.run(folder, TestCsv.tempDir().toString(), null);
        check("both configs are in the result", entries.size() == 2);
        check("the broken one is marked", entries.get(0).getName().equals("broken") && entries.get(0).failed());
        check("its error message says what is wrong", entries.get(0).getError().contains("nothere.csv"));
        check("the good one still ran after it", entries.get(1).getName().equals("good") && !entries.get(1).failed());

        String table = DatasetSuite.format(entries);
        check("the table shows FAILED and the reason", table.contains("FAILED") && table.contains("nothere.csv"));
        check("the summary counts the failure", table.contains("1 failed"));
    }

    private static void testErrors(){
        Path empty = TestCsv.tempDir();
        expectThrows("a folder without configs", () -> DatasetSuite.run(empty.toString(), empty.toString(), null));
        expectThrows("a folder that does not exist", () -> DatasetSuite.run(empty.resolve("none").toString(), empty.toString(), null));
    }

    private static void testSuiteCommand(){
        String folder = tinyFolder(false);
        Path out = TestCsv.tempDir();
        String report = out.resolve("table.csv").toString();

        TestCsv.Capture stdout = new TestCsv.Capture();
        TestCsv.Capture stderr = new TestCsv.Capture();
        int code = Cli.run(new String[]{"suite", folder, "--models", out.toString(), "--report", report}, stdout.stream(), stderr.stream());
        check("the suite command works (" + stderr.text().trim() + ")", code == Cli.OK);
        check("it prints the table", stdout.text().contains("good") && stdout.text().contains("accuracy"));
        check("it writes the report", new File(report).isFile());

        String broken = tinyFolder(true);
        TestCsv.Capture out2 = new TestCsv.Capture();
        TestCsv.Capture err2 = new TestCsv.Capture();
        int code2 = Cli.run(new String[]{"suite", broken, "--models", out.toString(), "--report", report}, out2.stream(), err2.stream());
        check("a failed data set makes the exit code 1", code2 == Cli.PROBLEM);
        check("the table is still printed", out2.text().contains("FAILED"));

        TestCsv.Capture out3 = new TestCsv.Capture();
        TestCsv.Capture err3 = new TestCsv.Capture();
        int code3 = Cli.run(new String[]{"suite", "a", "b"}, out3.stream(), err3.stream());
        check("two folders are a usage error", code3 == Cli.USAGE);

        TestCsv.Capture out4 = new TestCsv.Capture();
        TestCsv.Capture err4 = new TestCsv.Capture();
        check("help for the suite command", Cli.run(new String[]{"help", "suite"}, out4.stream(), err4.stream()) == Cli.OK && out4.text().contains("suite [folder]"));
    }
}

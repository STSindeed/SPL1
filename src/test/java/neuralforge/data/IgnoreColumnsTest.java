package neuralforge.data;

import neuralforge.TestCsv;
import neuralforge.cli.Cli;
import neuralforge.cli.ConfigException;
import neuralforge.cli.RunConfig;
import java.nio.file.Path;
import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class IgnoreColumnsTest{

    public static void main(String[] args){
        testIgnoreRemovesTheColumn();
        testIgnoredColumnMayHoldAnything();
        testPredictDoesNotNeedIgnoredColumns();
        testUnknownColumnNames();
        testContradictions();
        testTooFewTrainingRows();
        testRunConfigSetting();
        testTemplateAndDescribe();
        finish();
    }

    private static String leakFile(){
        StringBuilder sb = new StringBuilder("x,answer,label\n");
        for(int i = 0; i < 80; i++){
            boolean positive = i % 2 == 0;
            sb.append(i % 7).append(",").append(positive ? "yes" : "no").append(",").append(positive ? "pos" : "neg").append("\n");
        }
        return sb.toString();
    }

    private static CsvTable table(String text){
        Path dir = TestCsv.tempDir();
        return CsvReader.read(TestCsv.write(dir, "d.csv", text), true);
    }

    private static void testIgnoreRemovesTheColumn(){
        CsvTable table = table(leakFile());

        PreparedData with = DataPipeline.prepare(table, -1, new DataOptions());
        check("without ignore the leaking column is a feature", Arrays.asList(with.getPreprocessor().getFeatureNames()).toString().contains("answer"));

        PreparedData without = DataPipeline.prepare(table, -1, new DataOptions().ignore("answer"));
        check("with ignore it is not a feature", !Arrays.asList(without.getPreprocessor().getFeatureNames()).toString().contains("answer"));
        check("it is listed as dropped, with the reason", without.getPreprocessor().getDroppedColumns().toString().contains("answer: ignored"));
        check("the report says so", without.getReport().format().contains("'answer' is ignored"));
        check("the other column is still used", Arrays.asList(without.getPreprocessor().getFeatureNames()).contains("x"));
    }

    private static void testIgnoredColumnMayHoldAnything(){
        StringBuilder sb = new StringBuilder("x,notes,label\n");
        for(int i = 0; i < 60; i++){
            sb.append(i % 9).append(",").append(i % 5 == 0 ? "12o" : String.valueOf(i)).append(",").append(i % 2 == 0 ? "a" : "b").append("\n");
        }
        CsvTable table = table(sb.toString());
        PreparedData data = DataPipeline.prepare(table, -1, new DataOptions().ignore("notes"));
        check("a column with mixed text and numbers can be ignored", data.getTrain().size() > 0);
    }

    private static void testPredictDoesNotNeedIgnoredColumns(){
        Path dir = TestCsv.tempDir();
        String data = TestCsv.write(dir, "train.csv", leakFile());
        String model = dir.resolve("m.nfm").toString();
        String config = TestCsv.write(dir, "run.cfg", "[data]\nfile = " + data + "\ntarget = label\nignore = answer\n[train]\nepochs = 5\nprint_every = 0\n[output]\nmodel = " + model + "\n");

        TestCsv.Capture out = new TestCsv.Capture();
        TestCsv.Capture err = new TestCsv.Capture();
        int code = Cli.run(new String[]{"train", config}, out.stream(), err.stream());
        check("training with data.ignore works", code == 0);
        check("the settings show what is ignored", out.text().contains("ignoring [answer]"));

        String fresh = TestCsv.write(dir, "fresh.csv", "x\n3\n4\n");
        TestCsv.Capture out2 = new TestCsv.Capture();
        TestCsv.Capture err2 = new TestCsv.Capture();
        int code2 = Cli.run(new String[]{"predict", model, fresh}, out2.stream(), err2.stream());
        check("predict works on a file without the ignored column (" + err2.text().trim() + ")", code2 == 0);
    }

    private static String message(Runnable code){
        try{
            code.run();
        }catch(RuntimeException e){
            return e.getMessage();
        }
        return null;
    }

    private static void testUnknownColumnNames(){
        CsvTable table = table(leakFile());

        String categorical = message(() -> DataPipeline.prepare(table, -1, new DataOptions().categorical("zipcode")));
        check("unknown name in categorical", categorical != null && categorical.contains("data.categorical") && categorical.contains("'zipcode'"));
        check("the message lists the real columns", categorical != null && categorical.contains("[x, answer, label]"));

        String numeric = message(() -> DataPipeline.prepare(table, -1, new DataOptions().numeric("xx")));
        check("unknown name in numeric", numeric != null && numeric.contains("data.numeric"));

        String ignore = message(() -> DataPipeline.prepare(table, -1, new DataOptions().ignore("Answer")));
        check("names are case sensitive, like everywhere else", ignore != null && ignore.contains("data.ignore") && ignore.contains("'Answer'"));

        check("names that exist pass", message(() -> DataPipeline.prepare(table, -1, new DataOptions().categorical("x").ignore("answer"))) == null);
    }

    private static void testContradictions(){
        CsvTable table = table(leakFile());

        String target = message(() -> DataPipeline.prepare(table, -1, new DataOptions().ignore("label")));
        check("the target cannot be ignored", target != null && target.contains("target column 'label'") && target.contains("data.ignore"));

        String both = message(() -> DataPipeline.prepare(table, -1, new DataOptions().ignore("x").categorical("x")));
        check("ignored and typed at the same time", both != null && both.contains("'x'"));
    }

    private static void testTooFewTrainingRows(){
        CsvTable table = table(leakFile());

        String message = message(() -> DataPipeline.prepare(table, -1, new DataOptions().testFraction(0.99)));
        check("a test fraction that leaves 2 rows is refused", message != null && message.contains("leaves only") && message.contains("data.test_fraction"));

        check("a normal fraction passes", message(() -> DataPipeline.prepare(table, -1, new DataOptions().testFraction(0.5))) == null);
    }

    private static void testRunConfigSetting(){
        Path dir = TestCsv.tempDir();
        String text = "[data]\nfile = x.csv\nignore = id, name , notes\n";
        RunConfig config = RunConfig.fromFile(TestCsv.write(dir, "a.cfg", text), Arrays.asList());
        check("the list is read", config.getIgnore().equals(Arrays.asList("id", "name", "notes")));

        RunConfig set = RunConfig.fromFile(TestCsv.write(dir, "b.cfg", "[data]\nfile = x.csv\n"), Arrays.asList("data.ignore=zip"));
        check("--set works", set.getIgnore().equals(Arrays.asList("zip")));

        expectThrows("ignore and categorical overlap", () -> RunConfig.fromFile(
            TestCsv.write(dir, "c.cfg", "[data]\nfile = x.csv\nignore = a\ncategorical = a\n"), Arrays.asList()));
        expectThrows("ignore and numeric overlap", () -> RunConfig.fromFile(
            TestCsv.write(dir, "d.cfg", "[data]\nfile = x.csv\nignore = a\nnumeric = a\n"), Arrays.asList()));

        check("checkSetting accepts a good value", message(() -> RunConfig.checkSetting("train.learning_rate", "0.01", "x.cfg, line 3")) == null);
        String bad = message(() -> RunConfig.checkSetting("train.learning_rate", "abc", "x.cfg, line 3"));
        check("checkSetting names the line and the setting", bad != null && bad.contains("x.cfg, line 3") && bad.contains("train.learning_rate"));
        check("checkSetting refuses a value out of range", message(() -> RunConfig.checkSetting("train.learning_rate", "5000", "x.cfg, line 3")) != null);
        check("checkSetting refuses an unknown setting", message(() -> RunConfig.checkSetting("train.foo", "1", "x.cfg, line 3")) != null);
    }

    private static void testTemplateAndDescribe(){
        check("the template lists data.ignore", RunConfig.template().contains("# ignore = "));
        Path dir = TestCsv.tempDir();
        RunConfig config = RunConfig.fromFile(TestCsv.write(dir, "a.cfg", "[data]\nfile = x.csv\nignore = id\n"), Arrays.asList());
        check("describe shows the ignored columns", config.describe().contains("ignoring [id]"));
        RunConfig plain = RunConfig.fromFile(TestCsv.write(dir, "b.cfg", "[data]\nfile = x.csv\n"), Arrays.asList());
        check("describe is unchanged without them", !plain.describe().contains("ignoring"));
    }
}

package neuralforge.cli;

import neuralforge.TestCsv;
import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import static neuralforge.TestHelper.*;

public class CliTest{

    private static Path dir;
    private static String data;
    private static String config;
    private static String model;

    public static void main(String[] args){
        dir = TestCsv.tempDir();
        data = TestCsv.write(dir, "train.csv", TestCsv.learnable(300, 1));
        model = dir.resolve("m.nfm").toString();
        config = TestCsv.write(dir, "run.cfg", "[data]\nfile = " + data + "\ntarget = label\ntest_fraction = 0.25\n[model]\nhidden = 12\n"
            + "[train]\nepochs = 100\nbatch_size = 16\nlearning_rate = 0.01\nprint_every = 0\n[output]\nmodel = " + model + "\n");

        testIsCommand();
        testHelp();
        testUsageErrors();
        testTemplate();
        testTrain();
        testTrainErrors();
        testInspect();
        testPredict();
        testPredictErrors();
        testEvaluate();
        testEvaluateErrors();
        testWorkflowFromTemplate();
        finish();
    }

    private static class Outcome{

        final int code;
        final String out;
        final String err;

        Outcome(int code, String out, String err){
            this.code = code;
            this.out = out;
            this.err = err;
        }
    }

    private static Outcome cli(String... args){
        TestCsv.Capture out = new TestCsv.Capture();
        TestCsv.Capture err = new TestCsv.Capture();
        int code = Cli.run(args, out.stream(), err.stream());
        return new Outcome(code, out.text(), err.text());
    }

    private static void testIsCommand(){
        check("train", Cli.isCommand("train") && Cli.isCommand("SEARCH") && Cli.isCommand("PREDICT") && Cli.isCommand("evaluate") && Cli.isCommand("inspect")
            && Cli.isCommand("template") && Cli.isCommand("help"));
        check("help flags", Cli.isCommand("-h") && Cli.isCommand("--help"));
        check("demo names are not commands", !Cli.isCommand("mnist") && !Cli.isCommand("iris") && !Cli.isCommand("data") && !Cli.isCommand("eval"));
        check("command names", Cli.commandNames().contains("train") && Cli.commandNames().contains("search") && Cli.commandNames().size() == 8 && Cli.commandNames().contains("suite"));
        check("exit codes are distinct", Cli.OK == 0 && Cli.PROBLEM == 1 && Cli.USAGE == 2 && Cli.BUG == 3);
    }

    private static void testHelp(){
        Outcome none = cli();
        check("no arguments shows the overview", none.code == 0 && none.out.contains("NeuralForge command line") && none.out.contains("predict"));

        Outcome help = cli("help");
        check("help shows the overview", help.code == 0 && help.out.contains("quick start") || help.out.contains("A quick start"));
        check("--help too", cli("--help").code == 0);

        String[] commands = {"train", "search", "predict", "evaluate", "inspect", "template", "suite", "help"};
        boolean all = true;
        for(String command : commands){
            Outcome o = cli("help", command);
            all &= o.code == 0 && o.out.contains(command) && o.err.isEmpty();
        }
        check("help for every command", all);
        check("train help mentions --set", cli("help", "train").out.contains("--set"));
        check("search help mentions the dry run", cli("help", "search").out.contains("--dry-run") && cli("help", "search").out.contains("cross-validation"));
        check("predict help mentions the output columns", cli("help", "predict").out.contains("prob_<class>"));

        Outcome typo = cli("help", "trian");
        check("help for an unknown command, got " + typo.err, typo.code == 2 && typo.err.contains("did you mean 'train'"));
    }

    private static void testUsageErrors(){
        Outcome unknown = cli("trian", "x.cfg");
        check("unknown command with a hint, got " + unknown.err, unknown.code == 2 && unknown.err.contains("unknown command 'trian'") && unknown.err.contains("did you mean 'train'"));
        check("it points to help", unknown.err.contains("run 'help'"));
        check("nothing on stdout", unknown.out.isEmpty());

        Outcome far = cli("zzzzzzzz");
        check("far command without a hint", far.code == 2 && !far.err.contains("did you mean"));

        Outcome missing = cli("train");
        check("train without a config, got " + missing.err, missing.code == 2 && missing.err.contains("missing argument") && missing.err.contains("train <config file>"));

        Outcome many = cli("predict", "a", "b", "c");
        check("too many arguments, got " + many.err, many.code == 2 && many.err.contains("too many arguments") && many.err.contains("'c'"));

        Outcome option = cli("predict", "a.nfm", "b.csv", "--outptu", "x");
        check("unknown option with a hint, got " + option.err, option.code == 2 && option.err.contains("--outptu") && option.err.contains("did you mean 'output'"));

        Outcome noValue = cli("predict", "a.nfm", "b.csv", "--output");
        check("option without a value", noValue.code == 2 && noValue.err.contains("needs a value"));

        Outcome badSet = cli("train", config, "--set", "train.epochs");
        check("--set without =, got " + badSet.err, badSet.code == 2 && badSet.err.contains("key=value"));
    }

    private static void testTemplate(){
        Outcome shown = cli("template");
        check("template is printed", shown.code == 0 && shown.out.contains("[data]") && shown.out.contains("file = data/your_file.csv") && shown.out.contains("patience"));

        String path = dir.resolve("example.cfg").toString();
        Outcome written = cli("template", "--output", path);
        check("template is written, got " + written.out, written.code == 0 && written.out.contains("written to") && Files.exists(Paths.get(path)));
        check("the file is the template", TestCsv.read(path).equals(RunConfig.template()));

        Outcome again = cli("template", "--output", path);
        check("an existing file is not replaced, got " + again.err, again.code == 1 && again.err.contains("already exists") && again.err.contains("--force"));

        Outcome forced = cli("template", "--output", path, "--force");
        check("--force replaces it", forced.code == 0);

        Outcome argument = cli("template", "extra");
        check("template takes no arguments", argument.code == 2);

        Outcome inNewFolder = cli("template", "--output", dir.resolve("new/sub/folder/t.cfg").toString());
        check("missing folders are created", inNewFolder.code == 0 && Files.exists(dir.resolve("new/sub/folder/t.cfg")));
    }

    private static void testTrain(){
        Outcome o = cli("train", config);
        check("train succeeds, got " + o.err, o.code == 0 && o.err.isEmpty());
        check("train prints the result", o.out.contains("settings:") && o.out.contains("test accuracy") && o.out.contains("model saved to"));
        check("files exist", Files.exists(Paths.get(model)) && Files.exists(Paths.get(dir.resolve("m.nfp").toString())));

        String other = dir.resolve("m2.nfm").toString();
        Outcome set = cli("train", config, "--set", "train.epochs=3", "--set", "output.model=" + other, "--set", "model.hidden=4");
        check("--set works, got " + set.err, set.code == 0 && set.out.contains("3 epochs") && set.out.contains("[4]") && Files.exists(Paths.get(other)));
        check("the config file is unchanged", TestCsv.read(config).contains("epochs = 100"));
    }

    private static void testTrainErrors(){
        Outcome missing = cli("train", dir.resolve("nothing.cfg").toString());
        check("config not found, got " + missing.err, missing.code == 1 && missing.err.contains("config file not found"));

        String bad = TestCsv.write(dir, "bad.cfg", "[data]\nfile = x.csv\n[train]\nepoch = 5\n");
        Outcome typo = cli("train", bad);
        check("unknown setting names the line and suggests, got " + typo.err, typo.code == 1 && typo.err.contains("line 4") && typo.err.contains("did you mean 'train.epochs'"));

        Outcome badValue = cli("train", config, "--set", "train.epochs=many");
        check("a bad value from --set, got " + badValue.err, badValue.code == 1 && badValue.err.contains("--set train.epochs") && badValue.err.contains("whole number"));

        Outcome noData = cli("train", config, "--set", "data.file=" + dir.resolve("gone.csv"));
        check("data file not found, got " + noData.err, noData.code == 1 && noData.err.contains("file not found"));

        String noFile = TestCsv.write(dir, "nofile.cfg", "[train]\nepochs = 5\n");
        Outcome required = cli("train", noFile);
        check("data.file is required, got " + required.err, required.code == 1 && required.err.contains("data.file is required"));
    }

    private static void testInspect(){
        Outcome o = cli("inspect", model);
        check("inspect succeeds, got " + o.err, o.code == 0);
        check("it shows the task and the target", o.out.contains("binary classification") && o.out.contains("target 'label'"));
        check("it shows the classes", o.out.contains("classes:  neg, pos"));
        check("it shows the features", o.out.contains("color=blue") && o.out.contains("x"));
        check("it shows the unused columns", o.out.contains("columns that were not used") && o.out.contains("id:"));
        check("it shows the network", o.out.contains("Dense(") && o.out.contains("total parameters"));
        check("it shows the training notes", o.out.contains("training notes:") && o.out.contains("test_accuracy"));

        Outcome missing = cli("inspect", dir.resolve("nothing.nfm").toString());
        check("inspect of a missing model, got " + missing.err, missing.code == 1 && missing.err.contains("model file not found"));
    }

    private static void testPredict(){
        String newRows = TestCsv.write(dir, "new.csv", "x,color,id\n1.5,red,1\n-3,blue,2\n,green,3\n0.2,purple,4\n");

        Outcome defaultOutput = cli("predict", model, newRows);
        check("predict succeeds, got " + defaultOutput.err, defaultOutput.code == 0);
        String expected = dir.resolve("new_predictions.csv").toString();
        check("default output name, got " + defaultOutput.out, defaultOutput.out.contains("answers written to " + expected) && Files.exists(Paths.get(expected)));
        check("summary of the answers", defaultOutput.out.contains("predicted 4 rows") && defaultOutput.out.contains("neg") && defaultOutput.out.contains("pos"));
        check("the unseen color is reported", defaultOutput.out.contains("'purple'"));

        CsvTable answers = CsvReader.read(expected, true);
        check("answers have the extra columns", answers.columnCount() == 3 + 4 && answers.get(0, 3).length() > 0 && answers.getHeader()[3].equals("predicted_label"));
        check("one line per input row", answers.rowCount() == 4);
        check("the rule x + color is learned for clear cases", answers.get(0, 3).equals("pos") && answers.get(1, 3).equals("neg"));

        String chosen = dir.resolve("chosen.csv").toString();
        Outcome noProbabilities = cli("predict", model, newRows, "--output", chosen, "--no-probabilities");
        check("custom output without probabilities", noProbabilities.code == 0 && CsvReader.read(chosen, true).columnCount() == 5);

        Outcome inNewFolder = cli("predict", model, newRows, "--output=" + dir.resolve("out/deep/p.csv"));
        check("output in a new folder, option with =", inNewFolder.code == 0 && Files.exists(dir.resolve("out/deep/p.csv")));

        String semi = TestCsv.write(dir, "semi.csv", "x;color;id\n1.5;red;1\n-3;blue;2\n");
        Outcome semicolons = cli("predict", model, semi, "--output", dir.resolve("semi_out.csv").toString());
        check("semicolon file works, got " + semicolons.err, semicolons.code == 0);
        check("output keeps the delimiter", TestCsv.read(dir.resolve("semi_out.csv").toString()).split("\n")[0].equals("x;color;id;predicted_label;confidence;prob_neg;prob_pos"));
    }

    private static void testPredictErrors(){
        String newRows = TestCsv.write(dir, "ok.csv", "x,color\n1,red\n");

        Outcome noModel = cli("predict", dir.resolve("nothing.nfm").toString(), newRows);
        check("model not found, got " + noModel.err, noModel.code == 1 && noModel.err.contains("model file not found"));

        Outcome noData = cli("predict", model, dir.resolve("nothing.csv").toString());
        check("data not found, got " + noData.err, noData.code == 1 && noData.err.contains("file not found"));

        String noColumn = TestCsv.write(dir, "nocol.csv", "color\nred\n");
        Outcome missingColumn = cli("predict", model, noColumn);
        check("a column the model needs is missing, got " + missingColumn.err, missingColumn.code == 1 && missingColumn.err.contains("no column named 'x'"));

        String bad = TestCsv.write(dir, "badnum.csv", "x,color\n1,red\nabc,blue\n");
        Outcome badNumber = cli("predict", model, bad);
        check("a bad number, got " + badNumber.err, badNumber.code == 1 && badNumber.err.contains("line 3, column 'x'"));

        String headerOnly = TestCsv.write(dir, "empty.csv", "x,color\n");
        Outcome empty = cli("predict", model, headerOnly);
        check("no rows, got " + empty.err, empty.code == 1 && empty.err.contains("no rows"));

        String notText = dir.resolve("binary.csv").toString();
        try{
            Files.write(Paths.get(notText), new byte[]{(byte) 0xff, (byte) 0xfe, (byte) 0x80, 0x00, (byte) 0x81});
        }catch(java.io.IOException e){
            throw new RuntimeException(e);
        }
        Outcome binary = cli("predict", model, notText);
        check("a binary file, got " + binary.err, binary.code == 1 && binary.err.contains("not a plain text file"));

        check("no output file is left behind after a failure", !Files.exists(dir.resolve("badnum_predictions.csv")) && !Files.exists(dir.resolve("badnum_predictions.csv.tmp")));
    }

    private static void testEvaluate(){
        String test = TestCsv.write(dir, "test.csv", TestCsv.learnable(150, 21));
        Outcome o = cli("evaluate", model, test);
        check("evaluate succeeds, got " + o.err, o.code == 0);
        check("it reports the rows", o.out.contains("evaluated 150 of 150 rows"));
        check("it shows the matrix and the report", o.out.contains("confusion matrix") && o.out.contains("precision") && o.out.contains("macro f1"));
        check("it shows accuracy, loss and mistakes", o.out.contains("accuracy") && o.out.contains("loss") && o.out.contains("wrong"));
        check("it shows the common-class baseline", o.out.contains("always answering the most common class"));

        String errors = dir.resolve("errors.csv").toString();
        Outcome withErrors = cli("evaluate", model, test, "--errors", errors);
        check("errors option, got " + withErrors.err, withErrors.code == 0);
        if(withErrors.out.contains("were written to")){
            CsvTable wrong = CsvReader.read(errors, true);
            boolean allWrong = wrong.rowCount() > 0;
            for(int i = 0; i < wrong.rowCount(); i++){
                allWrong &= !wrong.get(i, 3).equals(wrong.get(i, 4));
            }
            check("every row in the errors file is wrong (label differs from the answer)", allWrong);
        }else{
            check("no mistakes means no file", withErrors.out.contains("no mistakes") && !Files.exists(Paths.get(errors)));
        }

        String mixed = TestCsv.write(dir, "mixed.csv", "x,color,label\n4,red,pos\n-4,blue,neg\n1,red,\n1,red,maybe\n");
        Outcome skipped = cli("evaluate", model, mixed);
        check("skipped rows are reported, got " + skipped.out, skipped.code == 0 && skipped.out.contains("evaluated 2 of 4 rows") && skipped.out.contains("have no label")
            && skipped.out.contains("'maybe'"));
        check("two easy rows are right", skipped.out.contains("accuracy 100.00%"));
    }

    private static void testEvaluateErrors(){
        String noTarget = TestCsv.write(dir, "notarget.csv", "x,color\n1,red\n");
        Outcome o = cli("evaluate", model, noTarget);
        check("no target column, got " + o.err, o.code == 1 && o.err.contains("no column 'label'") && o.err.contains("true labels"));

        Outcome usage = cli("evaluate", model);
        check("missing data file argument", usage.code == 2 && usage.err.contains("evaluate <model> <data.csv>"));
    }

    private static void testWorkflowFromTemplate(){
        Path work = TestCsv.tempDir();
        String cfg = work.resolve("run.cfg").toString();
        check("1. template", cli("template", "--output", cfg).code == 0);

        String text = TestCsv.read(cfg).replace("file = data/your_file.csv", "file = " + data).replace("# target = label", "target = label")
            .replace("model = models/model.nfm", "model = " + work.resolve("flow.nfm")).replace("print_every = 10", "print_every = 0")
            .replace("epochs = 100", "epochs = 60").replace("hidden = 16", "hidden = 12").replace("# learning_rate = 0.001", "learning_rate = 0.01");
        TestCsv.write(work, "run.cfg", text);

        check("2. train", cli("train", cfg).code == 0);
        check("3. inspect", cli("inspect", work.resolve("flow.nfm").toString()).out.contains("binary classification"));

        String rows = TestCsv.write(work, "rows.csv", "x,color\n3,red\n-3,blue\n");
        Outcome predict = cli("predict", work.resolve("flow.nfm").toString(), rows);
        check("4. predict, got " + predict.err, predict.code == 0 && Files.exists(work.resolve("rows_predictions.csv")));

        Outcome evaluate = cli("evaluate", work.resolve("flow.nfm").toString(), data);
        check("5. evaluate, got " + evaluate.err, evaluate.code == 0 && evaluate.out.contains("accuracy"));
    }
}

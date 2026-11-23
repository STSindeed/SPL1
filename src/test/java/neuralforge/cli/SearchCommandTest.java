package neuralforge.cli;

import neuralforge.TestCsv;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import static neuralforge.TestHelper.*;

public class SearchCommandTest{

    private static Path dir;
    private static String config;

    public static void main(String[] args){
        dir = TestCsv.tempDir();
        String data = TestCsv.write(dir, "data.csv", TestCsv.learnable(200, 3));
        config = TestCsv.write(dir, "search.cfg", "[data]\nfile = " + data + "\ntarget = label\n[model]\nhidden = 8\n"
            + "[train]\nepochs = 30\nbatch_size = 16\nlearning_rate = 0.01\nprint_every = 0\n[output]\nmodel = " + dir.resolve("s.nfm") + "\n"
            + "[search]\nmode = grid\nfolds = 3\nreport = " + dir.resolve("report.csv") + "\nbest_config = " + dir.resolve("best.cfg") + "\n"
            + "[space]\ntrain.learning_rate = grid 0.003 | 0.03\nmodel.dropout = grid 0 | 0.2\n");

        testHelp();
        testDryRun();
        testSearch();
        testOverrides();
        testTopOption();
        testUsageErrors();
        testConfigErrors();
        testTemplate();
        testBestConfigCanBeTrained();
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

    private static void testHelp(){
        Outcome overview = cli("help");
        check("the overview lists the search command", overview.out.contains("search") && overview.out.contains("hyperparameter search"));
        Outcome help = cli("help", "search");
        check("help for search, got " + help.err, help.code == 0 && help.out.contains("search <config file>") && help.out.contains("[space]") && help.out.contains("--dry-run") && help.out.contains("--top"));
        Outcome typo = cli("serach", "x.cfg");
        check("a typo of the command, got " + typo.err, typo.code == 2 && typo.err.contains("did you mean 'search'"));
    }

    private static void testDryRun(){
        Outcome o = cli("search", config, "--dry-run");
        check("dry run succeeds, got " + o.err, o.code == 0 && o.err.isEmpty());
        check("it counts candidates and trainings", o.out.contains("grid search: 4 candidates x 3 folds = 12 trainings, scored by accuracy"));
        check("it lists the candidates", o.out.contains("train.learning_rate=0.003; model.dropout=0") && o.out.contains("train.learning_rate=0.03; model.dropout=0.2"));
        check("it says nothing was trained", o.out.contains("dry run: nothing was trained"));
        check("no files were written", !Files.exists(dir.resolve("s.nfm")) && !Files.exists(dir.resolve("report.csv")));

        Outcome random = cli("search", config, "--dry-run", "--set", "search.mode=random", "--set", "search.trials=30", "--set", "space.train.learning_rate=log 0.001 0.1");
        check("random search with 30 trials lists 20 and the rest, got " + random.out, random.code == 0 && random.out.contains("random search: 30 candidates")
            && random.out.contains("... and 10 more"));

        String invalid = TestCsv.write(dir, "invalid.cfg", TestCsv.read(config).replace("hidden = 8", "hidden = none"));
        Outcome skipped = cli("search", invalid, "--dry-run");
        check("it warns about candidates that would be skipped, got " + skipped.out, skipped.code == 0 && skipped.out.contains("would be skipped: ")
            && skipped.out.contains("2 candidate(s) would be skipped"));
    }

    private static void testSearch(){
        Outcome o = cli("search", config);
        check("search succeeds, got " + o.err, o.code == 0 && o.err.isEmpty());
        check("it prints the settings of the base run", o.out.contains("settings of the base run:") && o.out.contains("[8]"));
        check("it prints the data preparation", o.out.contains("data preparation:") && o.out.contains("training rows for the search") && o.out.contains("test rows kept aside"));
        check("it prints the progress", o.out.contains("[1/4]") && o.out.contains("[4/4]"));
        check("it prints the ranking", o.out.contains("top 4 of 4 candidates") && o.out.contains("rank"));
        check("it prints the final test", o.out.contains("testing it once") && o.out.contains("confusion matrix") && o.out.contains("test accuracy"));
        check("it says where the files went", o.out.contains("model saved to") && o.out.contains("report with all candidates written to") && o.out.contains("best settings written to"));
        check("the files exist", Files.exists(dir.resolve("s.nfm")) && Files.exists(dir.resolve("s.nfp")) && Files.exists(dir.resolve("report.csv")) && Files.exists(dir.resolve("best.cfg")));

        Outcome inspect = cli("inspect", dir.resolve("s.nfm").toString());
        check("inspect shows the search notes, got " + inspect.out, inspect.code == 0 && inspect.out.contains("best_settings") && inspect.out.contains("cv_score"));
    }

    private static void testOverrides(){
        Outcome o = cli("search", config, "--set", "search.folds=2", "--set", "search.metric=loss", "--set", "search.refit=false",
            "--set", "output.model=" + dir.resolve("o.nfm"));
        check("overrides work, got " + o.err, o.code == 0 && o.out.contains("4 candidates x 2 folds = 8 trainings, scored by loss"));
        check("no refit: no final test and no model", !o.out.contains("testing it once") && !Files.exists(dir.resolve("o.nfm")));
    }

    private static void testTopOption(){
        Outcome one = cli("search", config, "--top", "1", "--set", "search.refit=false");
        check("--top 1 shows one candidate, got " + one.out, one.code == 0 && one.out.contains("top 1 of 4 candidates"));
        Outcome all = cli("search", config, "--top=10", "--set", "search.refit=false");
        check("--top above the number of candidates shows them all", all.out.contains("top 4 of 4 candidates"));
    }

    private static void testUsageErrors(){
        Outcome none = cli("search");
        check("no config, got " + none.err, none.code == 2 && none.err.contains("search <config file>"));

        Outcome extra = cli("search", config, "second");
        check("too many arguments", extra.code == 2 && extra.err.contains("too many arguments"));

        Outcome option = cli("search", config, "--dryrun");
        check("an option typo, got " + option.err, option.code == 2 && option.err.contains("did you mean 'dry-run'"));

        Outcome badTop = cli("search", config, "--top", "many");
        check("--top not a number, got " + badTop.err, badTop.code == 2 && badTop.err.contains("--top needs a whole number"));

        Outcome zeroTop = cli("search", config, "--top", "0");
        check("--top 0", zeroTop.code == 2 && zeroTop.err.contains("between 1 and"));

        Outcome badSet = cli("search", config, "--set", "search.folds");
        check("--set without =", badSet.code == 2 && badSet.err.contains("key=value"));
    }

    private static void testConfigErrors(){
        Outcome missing = cli("search", dir.resolve("nothing.cfg").toString());
        check("config not found, got " + missing.err, missing.code == 1 && missing.err.contains("config file not found"));

        String noSpace = TestCsv.write(dir, "nospace.cfg", "[data]\nfile = x.csv\n[search]\nmode = grid\n");
        Outcome empty = cli("search", noSpace);
        check("no [space], got " + empty.err, empty.code == 1 && empty.err.contains("nothing to search"));

        String typo = TestCsv.write(dir, "typo.cfg", "[data]\nfile = x.csv\n[space]\ntrain.learning_rat = log 0.001 0.1\n");
        Outcome unknown = cli("search", typo);
        check("a typo in the space names the line and suggests, got " + unknown.err, unknown.code == 1 && unknown.err.contains("line 4") && unknown.err.contains("did you mean 'train.learning_rate'"));

        String dataSetting = TestCsv.write(dir, "datakey.cfg", "[data]\nfile = x.csv\n[space]\ndata.seed = grid 1 | 2\n");
        Outcome data = cli("search", dataSetting);
        check("a data setting in the space, got " + data.err, data.code == 1 && data.err.contains("cannot be searched") && data.err.contains("prepared once"));

        String gridLog = TestCsv.write(dir, "gridlog.cfg", "[data]\nfile = x.csv\n[search]\nmode = grid\n[space]\ntrain.learning_rate = log 0.001 0.1\n");
        Outcome endless = cli("search", gridLog);
        check("grid search with log, got " + endless.err, endless.code == 1 && endless.err.contains("endlessly many values"));

        Outcome noData = cli("search", config, "--set", "data.file=" + dir.resolve("gone.csv"));
        check("the data file is missing, got " + noData.err, noData.code == 1 && noData.err.contains("file not found"));
    }

    private static void testTemplate(){
        Outcome plain = cli("template");
        check("the plain template has no search part", plain.code == 0 && !plain.out.contains("[space]"));

        Outcome withSearch = cli("template", "--search");
        check("template --search adds the search sections", withSearch.code == 0 && withSearch.out.contains("[search]") && withSearch.out.contains("[space]")
            && withSearch.out.contains("train.learning_rate = log"));

        String path = dir.resolve("tmpl.cfg").toString();
        Outcome written = cli("template", "--search", "--output", path);
        check("written to a file", written.code == 0 && TestCsv.read(path).contains("[space]"));

        Outcome dry = cli("search", path, "--dry-run");
        check("a dry run of the template, got " + dry.err, dry.code == 0 && dry.out.contains("random search: 20 candidates x 5 folds = 100 trainings"));
    }

    private static void testBestConfigCanBeTrained(){
        Path model = dir.resolve("from_best.nfm");
        Outcome o = cli("train", dir.resolve("best.cfg").toString(), "--set", "output.model=" + model);
        check("train accepts the best config, got " + o.err, o.code == 0 && o.out.contains("test accuracy") && Files.exists(model));
        check("it shows the winning settings in the log", o.out.contains("[8]"));
    }
}

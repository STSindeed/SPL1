package neuralforge.search;

import neuralforge.TestCsv;
import neuralforge.cli.ConfigException;
import neuralforge.cli.RunConfig;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import static neuralforge.TestHelper.*;

public class SearchConfigTest{

    private static final String BASE = "[data]\nfile = x.csv\n[model]\nhidden = 8\n[train]\nepochs = 5\n";

    public static void main(String[] args){
        testDefaults();
        testAllSettings();
        testSpaceAndBase();
        testCandidates();
        testInvalidCandidate();
        testSearchSettingErrors();
        testSpaceErrors();
        testGridMode();
        testEmptySpace();
        testOverrides();
        testTemplate();
        finish();
    }

    private static SearchConfig load(String text){
        return SearchConfig.fromText(text, "search.cfg");
    }

    private static String messageOf(String text){
        try{
            load(text);
        }catch(ConfigException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName() + ": " + e.getMessage();
        }
        return null;
    }

    private static void testDefaults(){
        SearchConfig c = load(BASE + "[space]\ntrain.learning_rate = log 0.001 0.1\n");
        check("random by default", c.getMode() == SearchConfig.Mode.RANDOM);
        check("5 folds", c.getFolds() == 5);
        check("20 trials", c.getTrials() == 20);
        check("seed", c.getSeed() == 42);
        check("accuracy", c.getMetric() == Metric.ACCURACY);
        check("refit", c.isRefit());
        check("max grid", c.getMaxGrid() == 200);
        check("no files", c.getReportPath() == null && c.getBestConfigPath() == null);
    }

    private static void testAllSettings(){
        SearchConfig c = load(BASE + "[search]\nmode = GRID\nfolds = 3\ntrials = 7\nseed = 9\nmetric = Macro_F1\nrefit = no\nmax_grid = 50\n"
            + "report = out/r.csv\nbest_config = out/best.cfg\n[space]\ntrain.batch_size = grid 8 | 16\n");
        check("mode", c.getMode() == SearchConfig.Mode.GRID);
        check("folds, trials, seed", c.getFolds() == 3 && c.getTrials() == 7 && c.getSeed() == 9);
        check("metric", c.getMetric() == Metric.MACRO_F1);
        check("refit off", !c.isRefit());
        check("max grid", c.getMaxGrid() == 50);
        check("files", c.getReportPath().equals("out/r.csv") && c.getBestConfigPath().equals("out/best.cfg"));
    }

    private static void testSpaceAndBase(){
        SearchConfig c = load(BASE + "[search]\nfolds = 3\n[space]\ntrain.learning_rate = log 0.001 0.1\nmodel.hidden = grid 8 | 16, 8\nmodel.dropout = uniform 0 0.3\n");
        check("the space keys are in file order", c.getSpace().keys().toString().equals("[train.learning_rate, model.hidden, model.dropout]"));
        check("the specifications", c.getSpace().get("model.hidden").size() == 2 && c.getSpace().get("train.learning_rate").getKind() == ParamSpec.Kind.LOG);

        check("the base run has its own settings", c.getBaseRun().getEpochs() == 5 && c.getBaseRun().getHidden().equals(Arrays.asList(8)));
        check("search and space settings are not in the base file", c.getBaseFile().get("search.folds") == null && c.getBaseFile().get("space.model.hidden") == null);
        check("run settings are in the base file", c.getBaseFile().get("train.epochs") != null);
    }

    private static void testCandidates(){
        SearchConfig c = load(BASE + "[space]\ntrain.learning_rate = grid 0.01\nmodel.hidden = grid 32, 16\n");
        Map<String, String> candidate = new LinkedHashMap<>();
        candidate.put("train.learning_rate", "0.003");
        candidate.put("model.hidden", "32, 16");
        candidate.put("train.batch_size", "64");

        RunConfig run = c.candidateConfig(candidate);
        check("the candidate's values are used", run.effectiveLearningRate() == 0.003 && run.getHidden().equals(Arrays.asList(32, 16)) && run.getBatchSize() == 64);
        check("everything else comes from the base", run.getEpochs() == 5 && run.getDataFile().equals("x.csv"));
        check("the base is not changed by making a candidate", c.getBaseRun().getHidden().equals(Arrays.asList(8)) && c.getBaseFile().get("train.batch_size") == null);

        String text = c.candidateFile(candidate).toText();
        check("the candidate as a config file text, got\n" + text, text.contains("learning_rate = 0.003") && text.contains("hidden = 32, 16") && text.contains("epochs = 5")
            && !text.contains("search") && !text.contains("space"));
    }

    private static void testInvalidCandidate(){
        SearchConfig c = load("[data]\nfile = x.csv\n[model]\nhidden = none\n[space]\nmodel.dropout = grid 0 | 0.3\n");
        Map<String, String> good = new LinkedHashMap<>();
        good.put("model.dropout", "0");
        check("a valid candidate", c.candidateConfig(good).getDropout() == 0.0);

        Map<String, String> bad = new LinkedHashMap<>();
        bad.put("model.dropout", "0.3");
        String message = null;
        try{
            c.candidateConfig(bad);
        }catch(ConfigException e){
            message = e.getMessage();
        }
        check("dropout without a hidden layer, got " + message, message != null && message.contains("needs at least one hidden layer"));

        Map<String, String> outOfRange = new LinkedHashMap<>();
        outOfRange.put("model.dropout", "7");
        String range = null;
        try{
            c.candidateConfig(outOfRange);
        }catch(ConfigException e){
            range = e.getMessage();
        }
        check("a value outside the allowed range, got " + range, range != null && range.contains("model.dropout") && range.contains("search candidate"));
    }

    private static void testSearchSettingErrors(){
        String key = messageOf(BASE + "[search]\nfold = 3\n[space]\ntrain.batch_size = grid 8\n");
        check("unknown search setting with a hint, got " + key, key != null && key.contains("search.cfg, line 8") && key.contains("unknown search setting 'search.fold'")
            && key.contains("did you mean 'search.folds'"));

        String mode = messageOf(BASE + "[search]\nmode = fast\n[space]\ntrain.batch_size = grid 8\n");
        check("bad mode, got " + mode, mode != null && mode.contains("grid or random"));

        String folds = messageOf(BASE + "[search]\nfolds = 1\n[space]\ntrain.batch_size = grid 8\n");
        check("one fold, got " + folds, folds != null && folds.contains("between 2 and 20"));

        String tooMany = messageOf(BASE + "[search]\nfolds = 99\n[space]\ntrain.batch_size = grid 8\n");
        check("too many folds", tooMany != null && tooMany.contains("between 2 and 20"));

        String words = messageOf(BASE + "[search]\ntrials = many\n[space]\ntrain.batch_size = grid 8\n");
        check("trials not a number, got " + words, words != null && words.contains("whole number"));

        String metric = messageOf(BASE + "[search]\nmetric = accurcy\n[space]\ntrain.batch_size = grid 8\n");
        check("metric typo, got " + metric, metric != null && metric.contains("did you mean 'accuracy'"));

        String refit = messageOf(BASE + "[search]\nrefit = maybe\n[space]\ntrain.batch_size = grid 8\n");
        check("refit not a boolean", refit != null && refit.contains("true or false"));

        String seed = messageOf(BASE + "[search]\nseed = 1.5\n[space]\ntrain.batch_size = grid 8\n");
        check("seed not whole", seed != null && seed.contains("search.seed must be a whole number"));

        String empty = messageOf(BASE + "[search]\nreport =\n[space]\ntrain.batch_size = grid 8\n");
        check("empty report path", empty != null && empty.contains("search.report must not be empty"));
    }

    private static void testSpaceErrors(){
        String data = messageOf(BASE + "[space]\ndata.test_fraction = grid 0.2 | 0.3\n");
        check("data settings cannot be searched, got " + data, data != null && data.contains("cannot be searched") && data.contains("prepared once"));

        String output = messageOf(BASE + "[space]\noutput.model = grid a | b\n");
        check("output settings cannot be searched, got " + output, output != null && output.contains("output.model cannot be searched"));

        String typo = messageOf(BASE + "[space]\ntrain.learning_rat = log 0.001 0.1\n");
        check("unknown setting with a hint, got " + typo, typo != null && typo.contains("unknown setting 'train.learning_rat'") && typo.contains("did you mean 'train.learning_rate'"));

        String nonsense = messageOf(BASE + "[space]\nbanana = grid 1 | 2\n");
        check("nonsense setting, got " + nonsense, nonsense != null && nonsense.contains("unknown setting 'banana'") && nonsense.contains("[model] and [train]"));

        String spec = messageOf(BASE + "[space]\ntrain.learning_rate = log 0 1\n");
        check("a wrong specification names line and setting, got " + spec, spec != null && spec.contains("search.cfg, line 8") && spec.contains("space.train.learning_rate")
            && spec.contains("positive"));

        String kind = messageOf(BASE + "[space]\ntrain.learning_rate = unifrom 0 1\n");
        check("a wrong kind has a hint", kind != null && kind.contains("did you mean 'uniform'"));

        String noFile = messageOf("[model]\nhidden = 8\n[space]\ntrain.batch_size = grid 8\n");
        check("the base run is checked too, got " + noFile, noFile != null && noFile.contains("data.file is required"));

        String badBase = messageOf("[data]\nfile = x.csv\n[train]\nepochs = ten\n[space]\ntrain.batch_size = grid 8\n");
        check("an error in the base run, got " + badBase, badBase != null && badBase.contains("train.epochs must be a whole number"));

        String twice = messageOf(BASE + "[space]\ntrain.batch_size = grid 8\ntrain.batch_size = grid 16\n");
        check("a setting twice in the space (config file rule), got " + twice, twice != null && twice.contains("is set twice"));
    }

    private static void testGridMode(){
        String endless = messageOf(BASE + "[search]\nmode = grid\n[space]\ntrain.learning_rate = log 0.001 0.1\n");
        check("grid search cannot use log, got " + endless, endless != null && endless.contains("endlessly many values") && endless.contains("set search.mode = random"));

        String big = messageOf(BASE + "[search]\nmode = grid\nmax_grid = 10\n[space]\ntrain.batch_size = range 1 4 1\nmodel.hidden = range 1 4 1\n");
        check("a grid that is too big, got " + big, big != null && big.contains("16 combinations") && big.contains("search.max_grid (10)"));

        SearchConfig ok = load(BASE + "[search]\nmode = grid\n[space]\ntrain.batch_size = range 1 4 1\nmodel.hidden = range 1 4 1\n");
        check("a grid within the limit", ok.getSpace().gridSize() == 16);

        SearchConfig mixed = load(BASE + "[space]\ntrain.learning_rate = log 0.001 0.1\nmodel.hidden = grid 8 | 16\n");
        check("random search with mixed kinds", mixed.getMode() == SearchConfig.Mode.RANDOM && mixed.getSpace().keys().size() == 2);
    }

    private static void testEmptySpace(){
        String none = messageOf(BASE + "[search]\nfolds = 3\n");
        check("no space, got " + none, none != null && none.contains("nothing to search"));
        String empty = messageOf(BASE);
        check("no search sections at all", empty != null && empty.contains("nothing to search"));
    }

    private static void testOverrides(){
        Path dir = TestCsv.tempDir();
        String file = TestCsv.write(dir, "s.cfg", BASE + "[search]\nfolds = 5\n[space]\ntrain.batch_size = grid 8 | 16\n");

        SearchConfig c = SearchConfig.fromFile(file, new ArrayList<>(Arrays.asList("search.folds=3", "train.epochs=9", "space.model.dropout=uniform 0 0.2")));
        check("a search setting is overridden", c.getFolds() == 3);
        check("a run setting is overridden", c.getBaseRun().getEpochs() == 9);
        check("a space line is added", c.getSpace().keys().toString().equals("[train.batch_size, model.dropout]"));

        String bad = null;
        try{
            SearchConfig.fromFile(file, new ArrayList<>(Arrays.asList("search.folds=many")));
        }catch(ConfigException e){
            bad = e.getMessage();
        }
        check("a bad override names --set, got " + bad, bad != null && bad.contains("--set search.folds"));
    }

    private static void testTemplate(){
        String text = RunConfig.template() + "\n" + SearchConfig.template();
        SearchConfig c = load(text);
        check("the template can be read", c.getMode() == SearchConfig.Mode.RANDOM && c.getTrials() == 20 && c.getFolds() == 5 && c.getMetric() == Metric.ACCURACY);
        check("the template has three settings in its space", c.getSpace().keys().size() == 3);
        check("random candidates can be made from it", HyperparameterSearch.candidates(c).size() == 20);

        for(String line : SearchConfig.template().split("\n")){
            if(line.startsWith("#") || line.isEmpty() || line.startsWith("[")){
                continue;
            }
            check("template line is a key = value line: " + line, line.contains(" = "));
        }
    }
}

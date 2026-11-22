package neuralforge.cli;

import neuralforge.TestCsv;
import neuralforge.data.DataOptions;
import neuralforge.preprocess.Imputer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import static neuralforge.TestHelper.*;

public class RunConfigTest{

    public static void main(String[] args){
        testDefaults();
        testAllSettings();
        testLists();
        testBooleans();
        testChoices();
        testNumberErrors();
        testUnknownSettings();
        testRequiredAndCombinations();
        testOverrides();
        testDataOptions();
        testTemplate();
        testDescribe();
        finish();
    }

    private static RunConfig load(String text){
        return RunConfig.fromText(text, "run.cfg");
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
        RunConfig c = load("data.file = x.csv\n");
        check("file", c.getDataFile().equals("x.csv"));
        check("target defaults to the last column", c.getTarget() == null);
        check("hidden", c.getHidden().equals(Arrays.asList(16)));
        check("activation", c.getActivation().equals("relu"));
        check("init", c.getInit().equals("auto"));
        check("epochs", c.getEpochs() == 100 && c.getBatchSize() == 32);
        check("optimizer", c.getOptimizer().equals("adam") && c.getSchedule().equals("constant"));
        check("no early stopping", c.getPatience() == 0);
        check("no regularization", c.getDropout() == 0.0 && c.getL2() == 0.0);
        check("output", c.getModelPath().equals("models/model.nfm") && c.getHistoryPath() == null);
        check("test fraction and seeds", c.getTestFraction() == 0.2 && c.getDataSeed() == 42 && c.getModelSeed() == 2026 && c.getTrainSeed() == 2026);
        check("usual learning rate of adam", c.effectiveLearningRate() == 0.001);
        check("impute", c.getImpute() == Imputer.Strategy.MEDIAN && c.isScaling() && !c.hasMissingIndicators());
    }

    private static void testAllSettings(){
        RunConfig c = load(String.join("\n",
            "[data]", "file = d.csv", "target = label", "test_fraction = 0.3", "seed = 7", "impute = mean", "missing_indicators = yes", "scale = no",
            "max_categories = 9", "force_classification = true", "bad_numbers_as_missing = on",
            "[model]", "hidden = 32, 16", "activation = TANH", "init = he", "dropout = 0.25", "l2 = 0.01", "seed = 5",
            "[train]", "epochs = 20", "batch_size = 8", "optimizer = sgd", "learning_rate = 0.05", "schedule = cosine", "patience = 4",
            "validation_fraction = 0.3", "seed = 9", "print_every = 0",
            "[output]", "model = out/m.nfm", "history = out/h.csv", ""));
        check("target", c.getTarget().equals("label"));
        check("data settings", c.getTestFraction() == 0.3 && c.getDataSeed() == 7 && c.getImpute() == Imputer.Strategy.MEAN
            && c.hasMissingIndicators() && !c.isScaling() && c.getMaxCategories() == 9 && c.isForcingClassification() && c.isBadNumbersAsMissing());
        check("hidden list", c.getHidden().equals(Arrays.asList(32, 16)));
        check("choice in upper case is accepted", c.getActivation().equals("tanh"));
        check("model settings", c.getInit().equals("he") && c.getDropout() == 0.25 && c.getL2() == 0.01 && c.getModelSeed() == 5);
        check("train settings", c.getEpochs() == 20 && c.getBatchSize() == 8 && c.getOptimizer().equals("sgd") && c.getSchedule().equals("cosine")
            && c.getPatience() == 4 && c.getValidationFraction() == 0.3 && c.getTrainSeed() == 9 && c.getPrintEvery() == 0);
        check("explicit learning rate", c.effectiveLearningRate() == 0.05);
        check("output settings", c.getModelPath().equals("out/m.nfm") && c.getHistoryPath().equals("out/h.csv"));
    }

    private static void testLists(){
        RunConfig c = load("data.file = x\ndata.missing_tokens = none, -, ,  n.a. \ndata.categorical = zip, region\nmodel.hidden = none\n");
        check("tokens, empty items dropped", c.getMissingTokens().equals(Arrays.asList("none", "-", "n.a.")));
        check("categorical columns", c.getCategorical().equals(Arrays.asList("zip", "region")));
        check("'none' is an empty list of layers", c.getHidden().isEmpty());
        check("empty value is an empty list too", load("data.file = x\nmodel.hidden =\n").getHidden().isEmpty());

        String badSize = messageOf("data.file = x\nmodel.hidden = 8, abc\n");
        check("bad layer size, got " + badSize, badSize != null && badSize.contains("run.cfg, line 2") && badSize.contains("model.hidden"));
        String big = messageOf("data.file = x\nmodel.hidden = 8, 99999\n");
        check("layer too big, got " + big, big != null && big.contains("99999"));
        String many = messageOf("data.file = x\nmodel.hidden = 1,1,1,1,1,1,1,1,1,1,1\n");
        check("too many layers, got " + many, many != null && many.contains("11 layers"));
    }

    private static void testBooleans(){
        String[] yes = {"true", "TRUE", "yes", "on", "1"};
        String[] no = {"false", "No", "off", "0"};
        boolean ok = true;
        for(String v : yes){
            ok &= load("data.file = x\ndata.scale = " + v + "\n").isScaling();
        }
        for(String v : no){
            ok &= !load("data.file = x\ndata.scale = " + v + "\n").isScaling();
        }
        check("all spellings of true and false", ok);

        String bad = messageOf("data.file = x\ndata.scale = maybe\n");
        check("bad boolean, got " + bad, bad != null && bad.contains("data.scale must be true or false, got 'maybe'") && bad.contains("line 2"));
    }

    private static void testChoices(){
        String optimizer = messageOf("data.file = x\ntrain.optimizer = adm\n");
        check("optimizer typo with a hint, got " + optimizer, optimizer != null && optimizer.contains("must be one of") && optimizer.contains("did you mean 'adam'"));

        String activation = messageOf("data.file = x\nmodel.activation = reluu\n");
        check("activation typo, got " + activation, activation != null && activation.contains("did you mean 'relu'"));

        String schedule = messageOf("data.file = x\ntrain.schedule = cosin\n");
        check("schedule typo, got " + schedule, schedule != null && schedule.contains("did you mean 'cosine'"));

        String far = messageOf("data.file = x\ntrain.optimizer = zzzzzzzzz\n");
        check("far choice without a hint, got " + far, far != null && !far.contains("did you mean"));
    }

    private static void testNumberErrors(){
        String notInt = messageOf("data.file = x\ntrain.epochs = ten\n");
        check("not a number, got " + notInt, notInt != null && notInt.contains("train.epochs must be a whole number, got 'ten'") && notInt.contains("line 2"));

        String decimal = messageOf("data.file = x\ntrain.epochs = 2.5\n");
        check("decimal for a whole number, got " + decimal, decimal != null && decimal.contains("whole number"));

        String range = messageOf("data.file = x\ntrain.epochs = 0\n");
        check("out of range, got " + range, range != null && range.contains("between 1 and"));

        String fraction = messageOf("data.file = x\ndata.test_fraction = 1.5\n");
        check("fraction above 1, got " + fraction, fraction != null && fraction.contains("data.test_fraction must be a number between"));

        String nan = messageOf("data.file = x\nmodel.dropout = NaN\n");
        check("NaN is refused, got " + nan, nan != null && nan.contains("model.dropout"));

        String dropout = messageOf("data.file = x\nmodel.dropout = 1.0\n");
        check("dropout 1 would drop everything, got " + dropout, dropout != null && dropout.contains("model.dropout"));

        String rate = messageOf("data.file = x\ntrain.learning_rate = 0\n");
        check("learning rate 0, got " + rate, rate != null && rate.contains("train.learning_rate"));

        String empty = messageOf("data.file =\n");
        check("empty file name, got " + empty, empty != null && empty.contains("data.file must not be empty"));
    }

    private static void testUnknownSettings(){
        String typo = messageOf("data.file = x\ntrain.epoch = 5\n");
        check("typo with a hint, got " + typo, typo != null && typo.contains("run.cfg, line 2") && typo.contains("unknown setting 'train.epoch'")
            && typo.contains("did you mean 'train.epochs'") && typo.contains("template"));

        String section = messageOf("data.file = x\n[trian]\nepochs = 5\n");
        check("typo in a section name, got " + section, section != null && section.contains("did you mean 'train.epochs'"));

        String nonsense = messageOf("data.file = x\nbanana.split = 1\n");
        check("nonsense setting has no hint, got " + nonsense, nonsense != null && nonsense.contains("unknown setting 'banana.split'") && !nonsense.contains("did you mean"));
    }

    private static void testRequiredAndCombinations(){
        String noFile = messageOf("train.epochs = 5\n");
        check("data.file is required, got " + noFile, noFile != null && noFile.contains("data.file is required"));

        String dropout = messageOf("data.file = x\nmodel.hidden = none\nmodel.dropout = 0.2\n");
        check("dropout needs a hidden layer, got " + dropout, dropout != null && dropout.contains("model.dropout needs at least one hidden layer"));
        check("no dropout without hidden layers is fine", messageOf("data.file = x\nmodel.hidden = none\n") == null);

        String both = messageOf("data.file = x\ndata.categorical = a, b\ndata.numeric = b\n");
        check("a column cannot be both, got " + both, both != null && both.contains("'b' is in both"));
    }

    private static void testOverrides(){
        Path dir = TestCsv.tempDir();
        String file = TestCsv.write(dir, "run.cfg", "[data]\nfile = x.csv\n[train]\nepochs = 5\n");

        List<String> sets = new ArrayList<>(Arrays.asList("train.epochs=50", "model.dropout=0.1", "model.hidden=8"));
        RunConfig c = RunConfig.fromFile(file, sets);
        check("override replaces", c.getEpochs() == 50);
        check("override adds", c.getDropout() == 0.1 && c.getHidden().equals(Arrays.asList(8)));

        List<String> bad = new ArrayList<>(Arrays.asList("train.epochs=ten"));
        String message = null;
        try{
            RunConfig.fromFile(file, bad);
        }catch(ConfigException e){
            message = e.getMessage();
        }
        check("an override is checked like the file, got " + message, message != null && message.contains("--set train.epochs") && message.contains("whole number"));

        String unknown = null;
        try{
            RunConfig.fromFile(file, new ArrayList<>(Arrays.asList("train.epoch=5")));
        }catch(ConfigException e){
            unknown = e.getMessage();
        }
        check("unknown override has a hint, got " + unknown, unknown != null && unknown.contains("did you mean 'train.epochs'"));
    }

    private static void testDataOptions(){
        RunConfig c = load("data.file = x\ndata.test_fraction = 0.35\ndata.seed = 3\ndata.impute = mean\ndata.missing_indicators = true\n"
            + "data.scale = false\ndata.ignore_case = false\ndata.max_categories = 7\ndata.max_classes = 9\ndata.max_missing_fraction = 0.8\n"
            + "data.missing_tokens = none\ndata.categorical = zip\ndata.numeric = rating\ndata.force_classification = true\ndata.bad_numbers_as_missing = true\n");
        DataOptions o = c.toDataOptions();
        check("fractions and seed", o.getTestFraction() == 0.35 && o.getSeed() == 3 && o.getMaxMissingFraction() == 0.8);
        check("imputation and switches", o.getImputation() == Imputer.Strategy.MEAN && o.hasMissingIndicators() && !o.isScaling() && !o.isIgnoringCase());
        check("limits", o.getMaxCategories() == 7 && o.getMaxClasses() == 9);
        check("extra missing token", o.isMissing("none") && o.isMissing("NONE"));
        check("forced types", o.isForcedCategorical("zip") && o.isForcedNumeric("rating"));
        check("force classification and bad numbers", o.isForcingClassification() && o.isBadNumbersAsMissing());
    }

    private static void testTemplate(){
        String text = RunConfig.template();
        RunConfig c = load(text);
        check("the template can be read", c.getDataFile().equals("data/your_file.csv"));
        RunConfig defaults = load("data.file = data/your_file.csv\n");
        check("the template has the default values", c.getHidden().equals(defaults.getHidden()) && c.getEpochs() == defaults.getEpochs()
            && c.getOptimizer().equals(defaults.getOptimizer()) && c.getModelPath().equals(defaults.getModelPath()) && c.getTestFraction() == defaults.getTestFraction());

        String[] keys = {"file", "target", "test_fraction", "seed", "missing_tokens", "categorical", "numeric", "impute", "missing_indicators", "scale",
            "ignore_case", "max_categories", "max_classes", "max_missing_fraction", "bad_numbers_as_missing", "force_classification", "hidden", "activation",
            "init", "dropout", "l2", "epochs", "batch_size", "optimizer", "learning_rate", "schedule", "patience", "validation_fraction", "print_every",
            "model", "history"};
        boolean all = true;
        for(String key : keys){
            all &= text.contains(key + " =");
        }
        check("every setting is in the template", all);

        StringBuilder uncommented = new StringBuilder();
        for(String line : text.split("\n")){
            if(line.startsWith("# ") && line.contains(" = ")){
                uncommented.append(line.substring(2)).append("\n");
            }else{
                uncommented.append(line).append("\n");
            }
        }
        check("commented examples are valid settings", messageOf(uncommented.toString()) == null);
    }

    private static void testDescribe(){
        String text = load("data.file = x.csv\ntrain.patience = 5\nmodel.hidden = 8, 4\n").describe();
        check("describe mentions the file", text.contains("x.csv"));
        check("describe mentions the layers", text.contains("[8, 4]"));
        check("describe mentions early stopping", text.contains("early stopping after 5 epochs"));
        check("target in describe", text.contains("(last column)"));
    }
}

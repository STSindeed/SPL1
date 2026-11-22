package neuralforge.cli;

import neuralforge.TestCsv;
import neuralforge.data.DataFormatException;
import neuralforge.io.ModelBundle;
import neuralforge.layer.DenseLayer;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import static neuralforge.TestHelper.*;

public class TrainingRunTest{

    private static String csv;
    private static Path dir;

    public static void main(String[] args){
        dir = TestCsv.tempDir();
        csv = TestCsv.write(dir, "data.csv", TestCsv.learnable(300, 1));

        testBasicRun();
        testReproducible();
        testSystemOutIsRestored();
        testEarlyStopping();
        testRegularization();
        testNoHiddenLayer();
        testArchitectureFromConfig();
        testEveryOptimizerAndSchedule();
        testDataProblems();
        finish();
    }

    private static String config(String model, String extra){
        return "[data]\nfile = " + csv + "\ntarget = label\ntest_fraction = 0.25\n"
            + "[model]\nhidden = 12\n"
            + "[train]\nepochs = 100\nbatch_size = 16\noptimizer = adam\nlearning_rate = 0.01\nprint_every = 0\n"
            + "[output]\nmodel = " + dir.resolve(model) + "\n" + extra;
    }

    private static TrainingRun.Result run(String text, TestCsv.Capture capture){
        return TrainingRun.run(RunConfig.fromText(text, "test.cfg"), capture.stream());
    }

    private static TrainingRun.Result run(String text){
        return run(text, new TestCsv.Capture());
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

    private static void testBasicRun(){
        TestCsv.Capture capture = new TestCsv.Capture();
        String history = dir.resolve("history.csv").toString();
        TrainingRun.Result result = run(config("basic.nfm", "history = " + history + "\n"), capture);

        check("it learns, accuracy " + result.getTestAccuracy(), result.getTestAccuracy() > 0.85);
        check("better than always answering the common class", result.getTestAccuracy() > result.getBaselineAccuracy() + 0.1);
        check("all epochs run", result.getEpochsRun() == 100 && !result.stoppedEarly());
        check("the matrix is for the test rows", result.getMatrix().total() == result.getData().getTest().size());
        check("test rows are a quarter", result.getData().getTest().size() >= 70 && result.getData().getTest().size() <= 80);
        check("loss is positive", result.getTestLoss() > 0);

        check("model file", Files.exists(Paths.get(result.getModelPath())));
        check("preprocessor file", Files.exists(Paths.get(ModelBundle.preprocessorPath(result.getModelPath()))));
        check("history file with a line per epoch", TestCsv.read(history).trim().split("\n").length == 101);

        String text = capture.text();
        check("the log shows the settings", text.contains("settings:") && text.contains("12"));
        check("the log shows the data preparation", text.contains("data preparation:") && text.contains("task: binary classification"));
        check("the log shows the result", text.contains("test accuracy") && text.contains("confusion matrix"));
        check("the log says where it saved", text.contains("model saved to") && text.contains("history saved to"));

        ModelBundle loaded = ModelBundle.load(result.getModelPath());
        check("the notes carry the test accuracy", loaded.getNotes().get("test_accuracy").equals(String.format(java.util.Locale.US, "%.4f", result.getTestAccuracy())));
        check("the notes carry the epochs", loaded.getNotes().get("epochs_run").equals("100"));
        check("the saved model gives the same answers", loaded.getNetwork().forward(result.getData().getTest().getFeatures())
            .approxEquals(result.getNetwork().forward(result.getData().getTest().getFeatures()), 0.0));
    }

    private static void testReproducible(){
        TrainingRun.Result a = run(config("rep_a.nfm", ""));
        TrainingRun.Result b = run(config("rep_b.nfm", ""));
        check("same settings, same result", a.getTestAccuracy() == b.getTestAccuracy() && a.getTestLoss() == b.getTestLoss());

        TrainingRun.Result c = run(config("rep_c.nfm", "").replace("[model]\nhidden = 12\n", "[model]\nhidden = 12\nseed = 99\n"));
        check("another model seed, another loss", c.getTestLoss() != a.getTestLoss());
    }

    private static void testSystemOutIsRestored(){
        PrintStream before = System.out;
        run(config("out.nfm", ""));
        check("System.out is back after a run", System.out == before);

        String broken = config("out2.nfm", "").replace(csv, dir.resolve("missing.csv").toString());
        messageOf(() -> run(broken));
        check("System.out is back after a failed run", System.out == before);
    }

    private static void testEarlyStopping(){
        TestCsv.Capture capture = new TestCsv.Capture();
        String text = config("early.nfm", "").replace("epochs = 100", "epochs = 400").replace("[train]\n", "[train]\npatience = 6\nvalidation_fraction = 0.2\n");
        TrainingRun.Result result = run(text, capture);

        check("it stopped early, ran " + result.getEpochsRun(), result.stoppedEarly() && result.getEpochsRun() < 400);
        check("it waited exactly the patience after the best epoch", result.getEpochsRun() - result.getBestEpoch() == 6);
        check("the log explains the validation part", capture.text().contains("early stopping watches"));
        check("the log says which weights were kept", capture.text().contains("weights of epoch " + result.getBestEpoch() + " were kept"));
        check("still a good model, accuracy " + result.getTestAccuracy(), result.getTestAccuracy() > 0.8);
        check("the test rows were not used for the choice", result.getData().getTest().size() == run(config("early_ref.nfm", "")).getData().getTest().size());
    }

    private static void testRegularization(){
        TrainingRun.Result result = run(config("reg.nfm", "").replace("hidden = 12", "hidden = 12\ndropout = 0.2\nl2 = 0.001"));
        check("dropout and L2 still learn, accuracy " + result.getTestAccuracy(), result.getTestAccuracy() > 0.8);
        check("the network has the L2 setting", result.getNetwork().getL2() == 0.001);
        check("the first layer has dropout, the output layer has none", result.getNetwork().getLayers().get(0).getDropoutRate() == 0.2
            && result.getNetwork().getLayers().get(1).getDropoutRate() == 0.0);
        check("the network is in prediction mode afterwards", !result.getNetwork().getLayers().get(0).isTraining());
    }

    private static void testNoHiddenLayer(){
        TrainingRun.Result result = run(config("logistic.nfm", "").replace("hidden = 12", "hidden = none"));
        check("one layer only", result.getNetwork().getLayers().size() == 1);
        check("it is the output layer, features in and classes out", result.getNetwork().getLayers().get(0).inputSize() == result.getData().getTrain().featureCount()
            && result.getNetwork().getLayers().get(0).outputSize() == 2);
        check("a linear model solves this problem, accuracy " + result.getTestAccuracy(), result.getTestAccuracy() > 0.85);
    }

    private static void testArchitectureFromConfig(){
        TrainingRun.Result result = run(config("arch.nfm", "").replace("hidden = 12", "hidden = 10, 6\nactivation = tanh").replace("epochs = 100", "epochs = 3"));
        java.util.List<DenseLayer> layers = result.getNetwork().getLayers();
        int features = result.getData().getTrain().featureCount();
        check("three layers", layers.size() == 3);
        check("sizes follow the config", layers.get(0).inputSize() == features && layers.get(0).outputSize() == 10 && layers.get(1).outputSize() == 6 && layers.get(2).outputSize() == 2);
        check("hidden activation", layers.get(0).getActivation().name().equals("tanh") && layers.get(1).getActivation().name().equals("tanh"));
        check("output activation is softmax", layers.get(2).getActivation().name().equals("softmax"));

        TrainingRun.Result leaky = run(config("leaky.nfm", "").replace("hidden = 12", "hidden = 4\nactivation = leaky_relu\ninit = xavier").replace("epochs = 100", "epochs = 2"));
        check("leaky relu", leaky.getNetwork().getLayers().get(0).getActivation().name().contains("leaky"));
    }

    private static void testEveryOptimizerAndSchedule(){
        boolean all = true;
        for(String optimizer : new String[]{"sgd", "momentum", "nesterov", "rmsprop", "adam"}){
            for(String schedule : new String[]{"constant", "step", "exp", "inverse", "cosine"}){
                String text = config("o.nfm", "").replace("epochs = 100", "epochs = 3").replace("optimizer = adam", "optimizer = " + optimizer + "\nschedule = " + schedule);
                TrainingRun.Result r = run(text);
                all &= r.getEpochsRun() == 3 && !Double.isNaN(r.getTestLoss());
            }
        }
        check("every optimizer with every schedule runs", all);

        String noRate = config("rate.nfm", "").replace("learning_rate = 0.01\n", "").replace("epochs = 100", "epochs = 2");
        check("default learning rate is accepted", run(noRate).getEpochsRun() == 2);
    }

    private static void testDataProblems(){
        String missing = messageOf(() -> run(config("x.nfm", "").replace(csv, dir.resolve("missing.csv").toString())));
        check("missing file, got " + missing, missing != null && missing.contains("file not found"));

        String noTarget = messageOf(() -> run(config("x.nfm", "").replace("target = label", "target = labell")));
        check("unknown target column, got " + noTarget, noTarget != null && noTarget.contains("no column named 'labell'"));

        StringBuilder numbers = new StringBuilder("x,price\n");
        for(int i = 0; i < 60; i++){
            numbers.append(i).append(",").append(10 + i * 1.37).append("\n");
        }
        String file = TestCsv.write(dir, "regression.csv", numbers.toString());
        String regression = messageOf(() -> run(config("x.nfm", "").replace(csv, file).replace("target = label", "target = price")));
        check("a regression target is explained, got " + regression, regression != null && regression.contains("regression") && regression.contains("forceClassification"));

        TrainingRun.Result last = run(config("last.nfm", "").replace("target = label\n", "").replace("epochs = 100", "epochs = 2"));
        check("without a target the last column is used", last.getData().getTargetName().equals("label"));
    }
}

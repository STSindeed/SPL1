package neuralforge.search;

import neuralforge.TestCsv;
import neuralforge.cli.ConfigFile;
import neuralforge.cli.RunConfig;
import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import neuralforge.data.DataOptions;
import neuralforge.data.DataReport;
import neuralforge.data.Dataset;
import neuralforge.data.LabeledRows;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import static neuralforge.TestHelper.*;

public class CrossValidatorTest{

    private static LabeledRows labeled;
    private static int[] trainRows;

    public static void main(String[] args){
        CsvTable table = CsvReader.read(TestCsv.write(TestCsv.tempDir(), "d.csv", TestCsv.learnable(240, 5)), true);
        labeled = LabeledRows.of(table, -1, new DataOptions(), new DataReport());
        trainRows = labeled.split(0.2, 42)[0];

        testMetric();
        testFoldsCoverEveryRowOnce();
        testFoldsAreStratified();
        testPreprocessingIsFittedInsideEveryFold();
        testFoldsAreReproducible();
        testSummaryMath();
        testEvaluate();
        testEvaluateIsReproducible();
        testEarlyStoppingInsideTheFolds();
        testMetricsAreRelated();
        finish();
    }

    private static RunConfig config(String... assignments){
        ConfigFile file = ConfigFile.parse("data.file = unused.csv\nmodel.hidden = 12\ntrain.epochs = 80\ntrain.batch_size = 16\ntrain.learning_rate = 0.01\n", "test");
        for(String assignment : assignments){
            file.override(assignment);
        }
        return RunConfig.fromConfigFile(file);
    }

    private static void testMetric(){
        check("labels", Metric.labels().toString().equals("[accuracy, macro_f1, loss]"));
        check("parse is not case sensitive", Metric.parse(" Macro_F1 ") == Metric.MACRO_F1 && Metric.parse("LOSS") == Metric.LOSS);
        expectThrows("unknown metric", () -> Metric.parse("speed"));
        check("direction", Metric.ACCURACY.higherIsBetter() && Metric.MACRO_F1.higherIsBetter() && !Metric.LOSS.higherIsBetter());
        check("isBetter for accuracy", Metric.ACCURACY.isBetter(0.9, 0.8) && !Metric.ACCURACY.isBetter(0.8, 0.9) && !Metric.ACCURACY.isBetter(0.8, 0.8));
        check("isBetter for loss", Metric.LOSS.isBetter(0.3, 0.5) && !Metric.LOSS.isBetter(0.5, 0.3));
    }

    private static void testFoldsCoverEveryRowOnce(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 5, 1);
        check("k folds", folds.size() == 5);

        int validationTotal = 0;
        boolean complete = true;
        for(int f = 0; f < folds.size(); f++){
            CrossValidator.Fold fold = folds.get(f);
            validationTotal += fold.getValidation().size();
            complete &= fold.getTrain().size() + fold.getValidation().size() == trainRows.length && fold.getIndex() == f;
            complete &= fold.getValidation().size() >= trainRows.length / 5 && fold.getValidation().size() <= trainRows.length / 5 + 1;
        }
        check("every row is validated exactly once", validationTotal == trainRows.length);
        check("training and validation parts together are all the rows, and the sizes are even", complete);
    }

    private static void testFoldsAreStratified(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 4, 2);
        int[] total = new int[2];
        for(int c : labeled.labelsOf(trainRows)){
            total[c]++;
        }
        boolean balanced = true;
        for(CrossValidator.Fold fold : folds){
            int[] counts = fold.getValidation().classCounts();
            for(int c = 0; c < 2; c++){
                balanced &= Math.abs(counts[c] - total[c] / 4.0) <= 1.0;
            }
        }
        check("every validation part has the class shares of all rows", balanced);
    }

    private static void testPreprocessingIsFittedInsideEveryFold(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 5, 3);
        boolean trainCentered = true;
        boolean validationNot = true;
        boolean finite = true;
        for(CrossValidator.Fold fold : folds){
            trainCentered &= Math.abs(mean(fold.getTrain(), 0)) < 1e-9;
            validationNot &= Math.abs(mean(fold.getValidation(), 0)) > 1e-4;
            finite &= allFinite(fold.getTrain()) && allFinite(fold.getValidation());
        }
        check("the training part of every fold has mean 0", trainCentered);
        check("the validation part of every fold has not", validationNot);
        check("no holes or infinities", finite);

        check("every fold has its own scaling", Math.abs(mean(folds.get(0).getValidation(), 0) - mean(folds.get(1).getValidation(), 0)) > 1e-6);
    }

    private static double mean(Dataset data, int column){
        double sum = 0.0;
        for(int i = 0; i < data.size(); i++){
            sum += data.getFeatures().get(i, column);
        }
        return sum / data.size();
    }

    private static boolean allFinite(Dataset data){
        for(int i = 0; i < data.size(); i++){
            for(int j = 0; j < data.featureCount(); j++){
                double v = data.getFeatures().get(i, j);
                if(Double.isNaN(v) || Double.isInfinite(v)){
                    return false;
                }
            }
        }
        return true;
    }

    private static void testFoldsAreReproducible(){
        List<CrossValidator.Fold> a = CrossValidator.prepareFolds(labeled, trainRows, 4, 9);
        List<CrossValidator.Fold> b = CrossValidator.prepareFolds(labeled, trainRows, 4, 9);
        List<CrossValidator.Fold> c = CrossValidator.prepareFolds(labeled, trainRows, 4, 10);
        boolean same = true;
        for(int f = 0; f < 4; f++){
            same &= a.get(f).getValidation().getFeatures().approxEquals(b.get(f).getValidation().getFeatures(), 0.0);
        }
        check("same seed, same folds", same);
        check("another seed, other folds", !a.get(0).getValidation().getFeatures().approxEquals(c.get(0).getValidation().getFeatures(), 0.0));
        expectThrows("one fold", () -> CrossValidator.prepareFolds(labeled, trainRows, 1, 1));
        expectThrows("more folds than rows", () -> CrossValidator.prepareFolds(labeled, Arrays.copyOf(trainRows, 3), 5, 1));
    }

    private static void testSummaryMath(){
        List<CrossValidator.FoldResult> results = new ArrayList<>();
        results.add(new CrossValidator.FoldResult(0, 10, 5, 0.6, 0.5, 1.0, 10, 0.1));
        results.add(new CrossValidator.FoldResult(1, 10, 5, 0.8, 0.7, 0.8, 10, 0.1));
        results.add(new CrossValidator.FoldResult(2, 10, 5, 1.0, 0.9, 0.6, 10, 0.3));
        CrossValidator.Summary summary = new CrossValidator.Summary(results);

        check("mean accuracy", near(summary.mean(Metric.ACCURACY), 0.8, 1e-12));
        check("mean macro f1", near(summary.mean(Metric.MACRO_F1), 0.7, 1e-12));
        check("mean loss", near(summary.mean(Metric.LOSS), 0.8, 1e-12));

        check("sample standard deviation", near(summary.std(Metric.ACCURACY), 0.2, 1e-12));
        check("total time", near(summary.totalSeconds(), 0.5, 1e-12));
        check("folds are listed", summary.getFolds().size() == 3 && summary.getFolds().get(2).get(Metric.ACCURACY) == 1.0);

        List<CrossValidator.FoldResult> one = new ArrayList<>();
        one.add(new CrossValidator.FoldResult(0, 10, 5, 0.6, 0.5, 1.0, 10, 0.1));
        check("a single result has no spread", new CrossValidator.Summary(one).std(Metric.ACCURACY) == 0.0);
    }

    private static void testEvaluate(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 4, 1);
        CrossValidator.Summary summary = CrossValidator.evaluate(folds, config());

        check("a result for every fold", summary.getFolds().size() == 4);
        boolean valid = true;
        for(CrossValidator.FoldResult r : summary.getFolds()){
            valid &= r.get(Metric.ACCURACY) >= 0 && r.get(Metric.ACCURACY) <= 1 && r.get(Metric.MACRO_F1) >= 0 && r.get(Metric.MACRO_F1) <= 1
                && r.get(Metric.LOSS) > 0 && r.getEpochsRun() == 80 && r.getSeconds() > 0;
            valid &= r.getTrainSize() + r.getValidationSize() == trainRows.length;
        }
        check("every score is a sensible number", valid);
        check("the problem is learnable, mean accuracy " + summary.mean(Metric.ACCURACY), summary.mean(Metric.ACCURACY) > 0.85);
        check("the spread is small for an easy problem", summary.std(Metric.ACCURACY) < 0.1);

        CrossValidator.Summary bad = CrossValidator.evaluate(folds, config("train.epochs=1", "train.learning_rate=0.00001"));
        check("a model that does not learn scores worse", bad.mean(Metric.ACCURACY) < summary.mean(Metric.ACCURACY) - 0.1 || bad.mean(Metric.LOSS) > summary.mean(Metric.LOSS));
    }

    private static void testEvaluateIsReproducible(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 3, 4);
        CrossValidator.Summary a = CrossValidator.evaluate(folds, config());
        CrossValidator.Summary b = CrossValidator.evaluate(folds, config());
        check("the same folds and settings give the same scores", a.mean(Metric.ACCURACY) == b.mean(Metric.ACCURACY) && a.mean(Metric.LOSS) == b.mean(Metric.LOSS));

        CrossValidator.Summary otherSeed = CrossValidator.evaluate(folds, config("model.seed=77"));
        check("another starting weights seed gives other scores", otherSeed.mean(Metric.LOSS) != a.mean(Metric.LOSS));
    }

    private static void testEarlyStoppingInsideTheFolds(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 3, 6);
        CrossValidator.Summary summary = CrossValidator.evaluate(folds, config("train.epochs=400", "train.patience=5", "train.validation_fraction=0.2"));
        boolean stopped = false;
        for(CrossValidator.FoldResult r : summary.getFolds()){
            stopped |= r.getEpochsRun() < 400;
        }
        check("with early stopping, at least one fold stops before 400 epochs", stopped);
        check("and the model is still good, accuracy " + summary.mean(Metric.ACCURACY), summary.mean(Metric.ACCURACY) > 0.8);
    }

    private static void testMetricsAreRelated(){
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 3, 7);
        CrossValidator.Summary summary = CrossValidator.evaluate(folds, config());
        check("accuracy and macro f1 are close for a good model", Math.abs(summary.mean(Metric.ACCURACY) - summary.mean(Metric.MACRO_F1)) < 0.1);
    }
}

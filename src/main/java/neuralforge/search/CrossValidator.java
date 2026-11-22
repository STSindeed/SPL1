package neuralforge.search;

import neuralforge.cli.RunConfig;
import neuralforge.cli.TrainingRun;
import neuralforge.data.CsvTable;
import neuralforge.data.DataReport;
import neuralforge.data.Dataset;
import neuralforge.data.LabeledRows;
import neuralforge.data.TablePreprocessor;
import neuralforge.math.Matrix;
import neuralforge.metrics.ConfusionMatrix;
import neuralforge.training.Evaluation;
import java.util.ArrayList;
import java.util.List;

public final class CrossValidator{

    public static class Fold{

        private final int index;
        private final Dataset train;
        private final Dataset validation;

        Fold(int index, Dataset train, Dataset validation){
            this.index = index;
            this.train = train;
            this.validation = validation;
        }

        public int getIndex(){
            return index;
        }

        public Dataset getTrain(){
            return train;
        }

        public Dataset getValidation(){
            return validation;
        }
    }

    public static class FoldResult{

        private final int fold;
        private final int trainSize;
        private final int validationSize;
        private final double accuracy;
        private final double macroF1;
        private final double loss;
        private final int epochsRun;
        private final double seconds;

        FoldResult(int fold, int trainSize, int validationSize, double accuracy, double macroF1, double loss, int epochsRun, double seconds){
            this.fold = fold;
            this.trainSize = trainSize;
            this.validationSize = validationSize;
            this.accuracy = accuracy;
            this.macroF1 = macroF1;
            this.loss = loss;
            this.epochsRun = epochsRun;
            this.seconds = seconds;
        }

        public int getFold(){
            return fold;
        }

        public int getTrainSize(){
            return trainSize;
        }

        public int getValidationSize(){
            return validationSize;
        }

        public int getEpochsRun(){
            return epochsRun;
        }

        public double getSeconds(){
            return seconds;
        }

        public double get(Metric metric){
            switch(metric){
                case ACCURACY:
                    return accuracy;
                case MACRO_F1:
                    return macroF1;
                default:
                    return loss;
            }
        }
    }

    public static class Summary{

        private final List<FoldResult> folds;

        Summary(List<FoldResult> folds){
            this.folds = folds;
        }

        public List<FoldResult> getFolds(){
            return new ArrayList<>(folds);
        }

        public double mean(Metric metric){
            double sum = 0.0;
            for(FoldResult fold : folds){
                sum += fold.get(metric);
            }
            return sum / folds.size();
        }

        public double std(Metric metric){
            if(folds.size() < 2){
                return 0.0;
            }
            double mean = mean(metric);
            double squares = 0.0;
            for(FoldResult fold : folds){
                double d = fold.get(metric) - mean;
                squares += d * d;
            }
            return Math.sqrt(squares / (folds.size() - 1));
        }

        public double totalSeconds(){
            double sum = 0.0;
            for(FoldResult fold : folds){
                sum += fold.getSeconds();
            }
            return sum;
        }
    }

    private CrossValidator(){
    }

    public static List<Fold> prepareFolds(LabeledRows labeled, int[] rows, int k, long seed){
        int[] labels = labeled.labelsOf(rows);
        int[][] positions = StratifiedKFold.folds(labels, labeled.classCount(), k, seed);

        CsvTable table = labeled.getTable();
        String[] classNames = labeled.getClassNames();
        List<Fold> folds = new ArrayList<>();
        for(int f = 0; f < k; f++){
            boolean[] inValidation = new boolean[rows.length];
            for(int position : positions[f]){
                inValidation[position] = true;
            }
            int[] validationRows = new int[positions[f].length];
            int[] trainRows = new int[rows.length - positions[f].length];
            int v = 0;
            int t = 0;
            for(int i = 0; i < rows.length; i++){
                if(inValidation[i]){
                    validationRows[v++] = rows[i];
                }else{
                    trainRows[t++] = rows[i];
                }
            }

            TablePreprocessor preprocessor = new TablePreprocessor(labeled.getOptions());
            preprocessor.fit(table, trainRows, labeled.getTargetIndex(), labeled.getProfiles(), new DataReport());
            Matrix trainFeatures = preprocessor.transform(table, trainRows, null, "training part");
            Matrix validationFeatures = preprocessor.transform(table, validationRows, null, "validation part");

            folds.add(new Fold(f, new Dataset(trainFeatures, labeled.labelsOf(trainRows), classNames),
                new Dataset(validationFeatures, labeled.labelsOf(validationRows), classNames)));
        }
        return folds;
    }

    public static Summary evaluate(List<Fold> folds, RunConfig config){
        List<FoldResult> results = new ArrayList<>();
        for(Fold fold : folds){
            long start = System.nanoTime();

            TrainingRun.Fitted fitted = TrainingRun.fit(config, fold.getTrain(), fold.getValidation(), 0, null);
            Evaluation evaluation = fitted.getTrainer().evaluate(fold.getValidation());
            ConfusionMatrix matrix = ConfusionMatrix.of(fold.getValidation().getLabels(), evaluation.getPredictions(), fold.getValidation().classCount());

            double seconds = (System.nanoTime() - start) / 1e9;
            results.add(new FoldResult(fold.getIndex(), fold.getTrain().size(), fold.getValidation().size(), evaluation.getAccuracy(),
                matrix.macroF1(), evaluation.getLoss(), fitted.getHistory().epochCount(), seconds));
        }
        return new Summary(results);
    }
}

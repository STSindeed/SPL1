package neuralforge.experiment;

import neuralforge.cli.RunConfig;
import neuralforge.cli.TrainingRun;
import neuralforge.data.Dataset;
import neuralforge.training.Evaluation;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public final class MnistTuning{

    public static class Result{

        private final MnistRecipe recipe;
        private final double trainAccuracy;
        private final double validationAccuracy;
        private final double validationLoss;
        private final double seconds;

        Result(MnistRecipe recipe, double trainAccuracy, double validationAccuracy, double validationLoss, double seconds){
            this.recipe = recipe;
            this.trainAccuracy = trainAccuracy;
            this.validationAccuracy = validationAccuracy;
            this.validationLoss = validationLoss;
            this.seconds = seconds;
        }

        public MnistRecipe getRecipe(){
            return recipe;
        }

        public double getTrainAccuracy(){
            return trainAccuracy;
        }

        public double getValidationAccuracy(){
            return validationAccuracy;
        }

        public double getValidationLoss(){
            return validationLoss;
        }

        public double getSeconds(){
            return seconds;
        }

        public double gap(){
            return trainAccuracy - validationAccuracy;
        }
    }

    private MnistTuning(){
    }

    public static List<MnistRecipe> ladder(int epochs){
        List<MnistRecipe> recipes = new ArrayList<>();

        MnistRecipe baseline = new MnistRecipe("baseline").hidden(128).optimizer("sgd", 0.1).epochs(epochs);
        recipes.add(baseline);

        MnistRecipe adam = baseline.copy("adam").optimizer("adam", 0.001);
        recipes.add(adam);

        MnistRecipe wider = adam.copy("two layers").hidden(256, 128);
        recipes.add(wider);

        MnistRecipe decay = wider.copy("cosine decay").schedule("cosine");
        recipes.add(decay);

        MnistRecipe dropout = decay.copy("dropout 0.2").dropout(0.2);
        recipes.add(dropout);

        MnistRecipe l2 = dropout.copy("l2 1e-5").l2(0.00001);
        recipes.add(l2);

        MnistRecipe augmented = dropout.copy("augment").augment(2, 8, 0.08);
        recipes.add(augmented);

        MnistRecipe big = augmented.copy("bigger + augment").hidden(512, 256).dropout(0.3);
        recipes.add(big);
        return recipes;
    }

    public static MnistRecipe best(int epochs){
        return new MnistRecipe("tuned").hidden(512, 256).optimizer("adam", 0.001).schedule("cosine").dropout(0.3)
            .augment(2, 8, 0.08).epochs(epochs);
    }

    public static List<Result> compare(Dataset train, Dataset validation, List<MnistRecipe> recipes, long seed, PrintStream out){
        List<Result> results = new ArrayList<>();
        for(int i = 0; i < recipes.size(); i++){
            MnistRecipe recipe = recipes.get(i);
            RunConfig config = recipe.toRunConfig(seed);

            long start = System.nanoTime();
            TrainingRun.Fitted fitted = TrainingRun.fit(config, train, validation, 0, null, recipe.newAugmenter(seed + 1));
            double seconds = (System.nanoTime() - start) / 1e9;

            Evaluation onTrain = fitted.getTrainer().evaluate(train);
            Evaluation onValidation = fitted.getTrainer().evaluate(validation);
            Result result = new Result(recipe, onTrain.getAccuracy(), onValidation.getAccuracy(), onValidation.getLoss(), seconds);
            results.add(result);

            if(out != null){
                out.println(String.format(Locale.US, "  [%d/%d] %-18s validation accuracy %.2f%%  (%.0fs)", i + 1, recipes.size(), recipe.getName(),
                    100 * result.validationAccuracy, seconds));
            }
        }
        return results;
    }

    public static String formatTable(List<Result> results){
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-18s %9s %9s %8s %8s %6s  %s\n", "recipe", "train acc", "valid acc", "gap", "val loss", "time", "settings"));
        for(Result r : results){
            sb.append(String.format(Locale.US, "%-18s %8.2f%% %8.2f%% %7.2f%% %8.4f %5.0fs  %s\n", r.recipe.getName(), 100 * r.trainAccuracy,
                100 * r.validationAccuracy, 100 * r.gap(), r.validationLoss, r.seconds, r.recipe.describe()));
        }
        return sb.toString();
    }
}

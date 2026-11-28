package neuralforge.experiment;

import neuralforge.augment.ImageAugmenter;
import neuralforge.cli.ConfigException;
import neuralforge.cli.RunConfig;
import neuralforge.data.Dataset;
import neuralforge.math.Matrix;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class MnistTuningTest{

    public static void main(String[] args){
        testRecipeBasics();
        testRecipeSettings();
        testRecipeErrors();
        testAugmentation();
        testDescribe();
        testLadder();
        testBest();
        testCompare();
        testCompareIsReproducible();
        testTable();
        finish();
    }

    private static void draw(Matrix m, int row, int kind, int dx, int dy, Random rng){
        for(int i = 0; i < 28 * 28; i++){
            m.set(row, i, rng.nextDouble() * 0.1);
        }
        for(int t = 5; t < 23; t++){
            switch(kind){
                case 0:
                    set(m, row, t + dx, 14 + dy);
                    set(m, row, t + dx, 15 + dy);
                    break;
                case 1:
                    set(m, row, 14 + dx, t + dy);
                    set(m, row, 15 + dx, t + dy);
                    break;
                case 2:
                    set(m, row, t + dx, t + dy);
                    set(m, row, t + dx + 1, t + dy);
                    break;
                default:
                    set(m, row, t + dx, 5 + dy);
                    set(m, row, t + dx, 22 + dy);
                    set(m, row, 5 + dx, t + dy);
                    set(m, row, 22 + dx, t + dy);
            }
        }
    }

    private static void set(Matrix m, int row, int x, int y){
        if(x >= 0 && x < 28 && y >= 0 && y < 28){
            m.set(row, y * 28 + x, 1.0);
        }
    }

    private static Dataset pictures(int perKind, long seed){
        Random rng = new Random(seed);
        Matrix x = new Matrix(perKind * 4, 28 * 28);
        int[] labels = new int[perKind * 4];
        for(int i = 0; i < perKind * 4; i++){
            int kind = i % 4;
            draw(x, i, kind, rng.nextInt(3) - 1, rng.nextInt(3) - 1, rng);
            labels[i] = kind;
        }
        return new Dataset(x, labels, new String[]{"bar", "post", "slash", "frame"});
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(RuntimeException e){
            return e.getMessage();
        }
        return null;
    }

    private static void testRecipeBasics(){
        expectThrows("a recipe needs a name", () -> new MnistRecipe(""));
        expectThrows("not null", () -> new MnistRecipe(null));

        MnistRecipe a = new MnistRecipe("a").hidden(32, 16).optimizer("adam", 0.002).epochs(7);
        MnistRecipe b = a.copy("b").hidden(8).epochs(3);
        check("a copy has its own name", b.getName().equals("b") && a.getName().equals("a"));
        check("changing the copy does not change the original", a.toRunConfig(1).getHidden().toString().equals("[32, 16]") && a.getEpochs() == 7);
        check("the copy has the changes", b.toRunConfig(1).getHidden().toString().equals("[8]") && b.getEpochs() == 3);
        check("and keeps the rest", b.toRunConfig(1).getOptimizer().equals("adam") && b.toRunConfig(1).effectiveLearningRate() == 0.002);
    }

    private static void testRecipeSettings(){
        MnistRecipe recipe = new MnistRecipe("r").hidden(64, 32).activation("tanh").optimizer("sgd", 0.05).schedule("cosine").batchSize(48)
            .dropout(0.25).l2(0.0001).epochs(9);
        RunConfig config = recipe.toRunConfig(77);
        check("layers", config.getHidden().toString().equals("[64, 32]"));
        check("activation", config.getActivation().equals("tanh"));
        check("optimizer, rate and schedule", config.getOptimizer().equals("sgd") && config.effectiveLearningRate() == 0.05 && config.getSchedule().equals("cosine"));
        check("batch and epochs", config.getBatchSize() == 48 && config.getEpochs() == 9);
        check("regularization", config.getDropout() == 0.25 && config.getL2() == 0.0001);
        check("the seed is used for the weights and the order of examples", config.getModelSeed() == 77 && config.getTrainSeed() == 77);
        check("silent by default", config.getPrintEvery() == 0);
        check("progress lines when asked", recipe.toRunConfig(77, 3).getPrintEvery() == 3);

        MnistRecipe usual = new MnistRecipe("u").hidden(16).optimizer("adam", 0.0);
        check("rate 0 means the usual rate of the optimizer", usual.toRunConfig(1).effectiveLearningRate() == 0.001);

        check("no hidden layer is possible", new MnistRecipe("n").toRunConfig(1).getHidden().isEmpty());
    }

    private static void testRecipeErrors(){
        String size = messageOf(() -> new MnistRecipe("x").hidden(0).toRunConfig(1));
        check("a layer of size 0, got " + size, size != null && size.contains("model.hidden"));

        String optimizer = messageOf(() -> new MnistRecipe("x").hidden(8).optimizer("adm", 0.1).toRunConfig(1));
        check("an unknown optimizer with a hint, got " + optimizer, optimizer != null && optimizer.contains("did you mean 'adam'"));

        String dropout = messageOf(() -> new MnistRecipe("x").dropout(0.3).toRunConfig(1));
        check("dropout without a hidden layer, got " + dropout, dropout != null && dropout.contains("hidden layer"));

        boolean config = false;
        try{
            new MnistRecipe("x").hidden(8).dropout(1.5).toRunConfig(1);
        }catch(ConfigException e){
            config = true;
        }
        check("the errors are ConfigExceptions, like in a config file", config);
    }

    private static void testAugmentation(){
        MnistRecipe plain = new MnistRecipe("p").hidden(8);
        check("no augmentation by default", !plain.hasAugmentation() && plain.newAugmenter(1) == null);

        MnistRecipe augmented = plain.copy("a").augment(2, 8, 0.1);
        check("augmentation is switched on", augmented.hasAugmentation());
        ImageAugmenter augmenter = augmented.newAugmenter(5);
        check("the augmenter is for 28 x 28 pictures", augmenter != null && augmenter.getSide() == 28 && augmenter.isActive());
        check("a shift alone is enough", plain.copy("s").augment(1, 0, 0).hasAugmentation());
        check("the original recipe is not changed", !plain.hasAugmentation());
        expectThrows("a rotation that is too big", () -> plain.copy("x").augment(0, 60, 0).newAugmenter(1));
    }

    private static void testDescribe(){
        String text = new MnistRecipe("d").hidden(256, 128).optimizer("adam", 0.001).schedule("cosine").batchSize(32).dropout(0.2).l2(0.00001)
            .augment(2, 8, 0.08).epochs(12).describe();
        check("layers, optimizer and rate, got " + text, text.startsWith("256, 128, adam 0.001 cosine, batch 32"));
        check("regularization without exponents, got " + text, text.contains("dropout 0.2") && text.contains("l2 0.00001"));
        check("augmentation, got " + text, text.contains("augment 2px/8deg/8%"));
        check("epochs, got " + text, text.endsWith("12 epochs"));

        String plain = new MnistRecipe("p").describe();
        check("a plain recipe, got " + plain, plain.startsWith("no hidden layer, sgd, batch 64") && !plain.contains("dropout") && !plain.contains("augment"));
    }

    private static void testLadder(){
        List<MnistRecipe> ladder = MnistTuning.ladder(5);
        check("eight recipes", ladder.size() == 8);

        String[] names = {"baseline", "adam", "two layers", "cosine decay", "dropout 0.2", "l2 1e-5", "augment", "bigger + augment"};
        boolean ok = true;
        for(int i = 0; i < names.length; i++){
            ok &= ladder.get(i).getName().equals(names[i]) && ladder.get(i).getEpochs() == 5;
            ladder.get(i).toRunConfig(1);
        }
        check("the names, the epochs, and every recipe is a valid configuration", ok);

        RunConfig baseline = ladder.get(0).toRunConfig(1);
        RunConfig adam = ladder.get(1).toRunConfig(1);
        RunConfig wider = ladder.get(2).toRunConfig(1);
        RunConfig decay = ladder.get(3).toRunConfig(1);
        RunConfig dropout = ladder.get(4).toRunConfig(1);
        check("baseline: one layer, sgd", baseline.getHidden().toString().equals("[128]") && baseline.getOptimizer().equals("sgd"));
        check("adam changes only the optimizer", adam.getOptimizer().equals("adam") && adam.getHidden().equals(baseline.getHidden()));
        check("two layers changes only the size", wider.getHidden().toString().equals("[256, 128]") && wider.getOptimizer().equals("adam") && wider.getSchedule().equals("constant"));
        check("cosine decay changes only the schedule", decay.getSchedule().equals("cosine") && decay.getHidden().equals(wider.getHidden()) && decay.getDropout() == 0.0);
        check("dropout changes only the dropout", dropout.getDropout() == 0.2 && dropout.getSchedule().equals("cosine") && dropout.getL2() == 0.0);
        check("l2 adds regularization", ladder.get(5).toRunConfig(1).getL2() == 0.00001 && !ladder.get(5).hasAugmentation());
        check("augment adds augmentation, not l2", ladder.get(6).hasAugmentation() && ladder.get(6).toRunConfig(1).getL2() == 0.0);
        check("the last one is bigger", ladder.get(7).toRunConfig(1).getHidden().toString().equals("[512, 256]") && ladder.get(7).hasAugmentation());
        check("only the last four steps change pictures or size", !ladder.get(4).hasAugmentation() && !ladder.get(0).hasAugmentation());
    }

    private static void testBest(){
        MnistRecipe best = MnistTuning.best(15);
        check("the best recipe is valid and has the epochs asked for", best.toRunConfig(1).getEpochs() == 15 && best.getName().equals("tuned"));
        check("it uses augmentation and dropout", best.hasAugmentation() && best.toRunConfig(1).getDropout() > 0.0);
    }

    private static List<MnistRecipe> smallRecipes(){
        List<MnistRecipe> recipes = new ArrayList<>();
        MnistRecipe plain = new MnistRecipe("plain").hidden(24).optimizer("adam", 0.003).epochs(6);
        recipes.add(plain);
        recipes.add(plain.copy("augmented").augment(1, 5, 0.05));
        recipes.add(plain.copy("weak").optimizer("sgd", 0.0001).epochs(1));
        return recipes;
    }

    private static void testCompare(){
        Dataset train = pictures(40, 1);
        Dataset validation = pictures(15, 2);
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        List<MnistTuning.Result> results = MnistTuning.compare(train, validation, smallRecipes(), 3, new java.io.PrintStream(bytes));

        check("a result for every recipe", results.size() == 3);
        check("the recipes are in the order given", results.get(0).getRecipe().getName().equals("plain") && results.get(2).getRecipe().getName().equals("weak"));
        check("the plain recipe learns the pictures, validation accuracy " + results.get(0).getValidationAccuracy(), results.get(0).getValidationAccuracy() > 0.9);
        check("the augmented recipe learns them too, validation accuracy " + results.get(1).getValidationAccuracy(), results.get(1).getValidationAccuracy() > 0.85);
        check("a recipe that hardly trains is worse", results.get(2).getValidationAccuracy() < results.get(0).getValidationAccuracy());

        boolean sensible = true;
        for(MnistTuning.Result r : results){
            sensible &= r.getTrainAccuracy() >= 0 && r.getTrainAccuracy() <= 1 && r.getValidationLoss() > 0 && r.getSeconds() > 0
                && near(r.gap(), r.getTrainAccuracy() - r.getValidationAccuracy(), 1e-12);
        }
        check("accuracies are fractions, the loss and the time are positive, the gap is train minus validation", sensible);

        String printed = bytes.toString();
        check("a progress line for every recipe, got\n" + printed, printed.contains("[1/3] plain") && printed.contains("[3/3] weak") && printed.contains("validation accuracy"));
    }

    private static void testCompareIsReproducible(){
        Dataset train = pictures(30, 4);
        Dataset validation = pictures(10, 5);
        List<MnistTuning.Result> a = MnistTuning.compare(train, validation, smallRecipes(), 9, null);
        List<MnistTuning.Result> b = MnistTuning.compare(train, validation, smallRecipes(), 9, null);
        boolean same = true;
        for(int i = 0; i < a.size(); i++){
            same &= a.get(i).getValidationAccuracy() == b.get(i).getValidationAccuracy() && a.get(i).getValidationLoss() == b.get(i).getValidationLoss();
        }
        check("the same seed gives the same results, also with augmentation", same);

        List<MnistTuning.Result> other = MnistTuning.compare(train, validation, smallRecipes(), 10, null);
        check("another seed gives other results", other.get(0).getValidationLoss() != a.get(0).getValidationLoss());

        Dataset wrong = new Dataset(new Matrix(8, 10), new int[]{0, 1, 0, 1, 0, 1, 0, 1}, new String[]{"a", "b"});
        String message = messageOf(() -> MnistTuning.compare(wrong, wrong, java.util.Arrays.asList(smallRecipes().get(1)), 1, null));
        check("augmentation of data that is not 28 x 28, got " + message, message != null && message.contains("784"));
    }

    private static void testTable(){
        Dataset train = pictures(20, 6);
        Dataset validation = pictures(8, 7);
        List<MnistRecipe> recipes = smallRecipes();
        String table = MnistTuning.formatTable(MnistTuning.compare(train, validation, recipes, 2, null));
        check("a header", table.startsWith("recipe") && table.contains("train acc") && table.contains("valid acc") && table.contains("gap") && table.contains("val loss"));
        check("a line for every recipe", table.split("\n").length == 4);
        check("every recipe with its settings", table.contains("plain") && table.contains("augmented") && table.contains("augment 1px/5deg/5%") && table.contains("sgd 0.0001"));
        check("percent signs", table.contains("%"));
    }
}

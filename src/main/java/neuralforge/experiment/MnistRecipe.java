package neuralforge.experiment;

import neuralforge.augment.ImageAugmenter;
import neuralforge.cli.RunConfig;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MnistRecipe{

    private final String name;
    private List<Integer> hidden = new ArrayList<>();
    private String activation = "relu";
    private String optimizer = "sgd";

    private double rate = 0.0;
    private String schedule = "constant";
    private int batchSize = 64;
    private double dropout = 0.0;
    private double l2 = 0.0;
    private int epochs = 10;
    private double shift = 0.0;
    private double rotation = 0.0;
    private double scale = 0.0;

    public MnistRecipe(String name){
        if(name == null || name.trim().isEmpty()){
            throw new IllegalArgumentException("a recipe needs a name");
        }
        this.name = name;
    }

    public MnistRecipe copy(String newName){
        MnistRecipe copy = new MnistRecipe(newName);
        copy.hidden = new ArrayList<>(hidden);
        copy.activation = activation;
        copy.optimizer = optimizer;
        copy.rate = rate;
        copy.schedule = schedule;
        copy.batchSize = batchSize;
        copy.dropout = dropout;
        copy.l2 = l2;
        copy.epochs = epochs;
        copy.shift = shift;
        copy.rotation = rotation;
        copy.scale = scale;
        return copy;
    }

    public MnistRecipe hidden(int... sizes){
        hidden = new ArrayList<>();
        for(int size : sizes){
            hidden.add(size);
        }
        return this;
    }

    public MnistRecipe activation(String name){
        this.activation = name;
        return this;
    }

    public MnistRecipe optimizer(String name, double rate){
        this.optimizer = name;
        this.rate = rate;
        return this;
    }

    public MnistRecipe schedule(String name){
        this.schedule = name;
        return this;
    }

    public MnistRecipe batchSize(int size){
        this.batchSize = size;
        return this;
    }

    public MnistRecipe dropout(double rate){
        this.dropout = rate;
        return this;
    }

    public MnistRecipe l2(double strength){
        this.l2 = strength;
        return this;
    }

    public MnistRecipe epochs(int epochs){
        this.epochs = epochs;
        return this;
    }

    public MnistRecipe augment(double shift, double rotationDegrees, double scaleChange){
        this.shift = shift;
        this.rotation = rotationDegrees;
        this.scale = scaleChange;
        return this;
    }

    public String getName(){
        return name;
    }

    public int getEpochs(){
        return epochs;
    }

    public boolean hasAugmentation(){
        return shift > 0.0 || rotation > 0.0 || scale > 0.0;
    }

    public ImageAugmenter newAugmenter(long seed){
        if(!hasAugmentation()){
            return null;
        }
        return new ImageAugmenter(28, shift, rotation, scale, seed);
    }

    public RunConfig toRunConfig(long seed){
        return toRunConfig(seed, 0);
    }

    public RunConfig toRunConfig(long seed, int printEvery){
        StringBuilder text = new StringBuilder();
        text.append("data.file = mnist\n");
        text.append("model.hidden = ").append(hidden.isEmpty() ? "none" : join(hidden)).append("\n");
        text.append("model.activation = ").append(activation).append("\n");
        text.append("model.dropout = ").append(dropout).append("\n");
        text.append("model.l2 = ").append(l2).append("\n");
        text.append("model.seed = ").append(seed).append("\n");
        text.append("train.epochs = ").append(epochs).append("\n");
        text.append("train.batch_size = ").append(batchSize).append("\n");
        text.append("train.optimizer = ").append(optimizer).append("\n");
        if(rate > 0.0){
            text.append("train.learning_rate = ").append(rate).append("\n");
        }
        text.append("train.schedule = ").append(schedule).append("\n");
        text.append("train.seed = ").append(seed).append("\n");
        text.append("train.print_every = ").append(printEvery).append("\n");
        return RunConfig.fromText(text.toString(), "recipe " + name);
    }

    private static String join(List<Integer> sizes){
        StringBuilder sb = new StringBuilder();
        for(int i = 0; i < sizes.size(); i++){
            if(i > 0){
                sb.append(", ");
            }
            sb.append(sizes.get(i));
        }
        return sb.toString();
    }

    private static String plain(double value){
        return BigDecimal.valueOf(value).stripTrailingZeros().toPlainString();
    }

    public String describe(){
        StringBuilder sb = new StringBuilder();
        sb.append(hidden.isEmpty() ? "no hidden layer" : join(hidden));
        sb.append(", ").append(optimizer);
        if(rate > 0.0){
            sb.append(" ").append(plain(rate));
        }
        if(!schedule.equals("constant")){
            sb.append(" ").append(schedule);
        }
        sb.append(", batch ").append(batchSize);
        if(dropout > 0.0){
            sb.append(", dropout ").append(plain(dropout));
        }
        if(l2 > 0.0){
            sb.append(", l2 ").append(plain(l2));
        }
        if(hasAugmentation()){
            sb.append(String.format(Locale.US, ", augment %.0fpx/%.0fdeg/%.0f%%", shift, rotation, scale * 100));
        }
        sb.append(", ").append(epochs).append(" epochs");
        return sb.toString();
    }
}

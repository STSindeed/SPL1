package neuralforge.search;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public enum Metric{

    ACCURACY("accuracy", true),

    MACRO_F1("macro_f1", true),

    LOSS("loss", false);

    private final String label;
    private final boolean higherIsBetter;

    Metric(String label, boolean higherIsBetter){
        this.label = label;
        this.higherIsBetter = higherIsBetter;
    }

    public String label(){
        return label;
    }

    public boolean higherIsBetter(){
        return higherIsBetter;
    }

    public boolean isBetter(double a, double b){
        return higherIsBetter ? a > b : a < b;
    }

    public static Metric parse(String text){
        String lower = text.trim().toLowerCase(Locale.ROOT);
        for(Metric metric : values()){
            if(metric.label.equals(lower)){
                return metric;
            }
        }
        throw new IllegalArgumentException("unknown metric '" + text + "'");
    }

    public static List<String> labels(){
        List<String> labels = new ArrayList<>();
        for(Metric metric : values()){
            labels.add(metric.label);
        }
        return labels;
    }
}

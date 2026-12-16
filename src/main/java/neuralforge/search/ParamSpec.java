package neuralforge.search;

import neuralforge.cli.Suggestions;
import neuralforge.data.NumberText;
import java.math.BigDecimal;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

public class ParamSpec{

    public enum Kind{
        GRID,
        RANGE,
        UNIFORM,
        LOG,
        INT
    }

    private static final List<String> KIND_NAMES = Arrays.asList("grid", "range", "uniform", "log", "int");
    private static final int MAX_RANGE_VALUES = 10000;

    private final Kind kind;

    private final List<String> values;
    private final double low;
    private final double high;

    private ParamSpec(Kind kind, List<String> values, double low, double high){
        this.kind = kind;
        this.values = values;
        this.low = low;
        this.high = high;
    }

    public static ParamSpec parse(String text){
        String trimmed = text.trim();
        if(trimmed.isEmpty()){
            throw new IllegalArgumentException("there is nothing after the =, expected for example 'grid 8 | 16' or 'log 0.001 0.1'");
        }
        int space = 0;
        while(space < trimmed.length() && !Character.isWhitespace(trimmed.charAt(space))){
            space++;
        }
        String kindName = trimmed.substring(0, space).toLowerCase(Locale.ROOT);
        String rest = trimmed.substring(space).trim();

        switch(kindName){
            case "grid":
                return parseGrid(rest);
            case "range":
                return parseRange(rest);
            case "uniform":
                return parseUniform(rest);
            case "log":
                return parseLog(rest);
            case "int":
                return parseInt(rest);
            default:
                throw new IllegalArgumentException("unknown kind '" + kindName + "', it must be one of " + KIND_NAMES + Suggestions.hint(kindName, KIND_NAMES));
        }
    }

    private static ParamSpec parseGrid(String rest){
        if(rest.isEmpty()){
            throw new IllegalArgumentException("'grid' needs values, for example: grid 8 | 16 | 32");
        }
        List<String> values = new ArrayList<>();
        for(String part : rest.split("\\|", -1)){
            String value = part.trim();
            if(value.isEmpty()){
                throw new IllegalArgumentException("'grid' has an empty value, the values are separated by | and none may be empty");
            }
            if(!values.contains(value)){
                values.add(value);
            }
        }
        return new ParamSpec(Kind.GRID, values, Double.NaN, Double.NaN);
    }

    private static ParamSpec parseRange(String rest){
        double[] n = numbers(rest, 3, "range", "lo hi step, for example: range 16 64 16");
        double lo = n[0];
        double hi = n[1];
        double step = n[2];
        if(!(step > 0.0)){
            throw new IllegalArgumentException("the step of 'range' must be greater than 0");
        }
        if(lo > hi){
            throw new IllegalArgumentException("'range' starts at " + format(lo) + " but ends at " + format(hi));
        }
        long count = (long) Math.floor((hi - lo) / step + 1e-9) + 1;
        if(count > MAX_RANGE_VALUES){
            throw new IllegalArgumentException("'range' has " + count + " values, at most " + MAX_RANGE_VALUES + " are allowed");
        }
        boolean whole = NumberText.isWhole(lo) && NumberText.isWhole(step);
        List<String> values = new ArrayList<>();
        for(long i = 0; i < count; i++){
            double v = lo + i * step;
            values.add(whole ? Long.toString((long) v) : format(v));
        }
        return new ParamSpec(Kind.RANGE, values, lo, hi);
    }

    private static ParamSpec parseUniform(String rest){
        double[] n = numbers(rest, 2, "uniform", "lo hi, for example: uniform 0 0.4");
        if(!(n[0] < n[1])){
            throw new IllegalArgumentException("'uniform' needs lo < hi, got " + format(n[0]) + " and " + format(n[1]));
        }
        return new ParamSpec(Kind.UNIFORM, null, n[0], n[1]);
    }

    private static ParamSpec parseLog(String rest){
        double[] n = numbers(rest, 2, "log", "lo hi, for example: log 0.0001 0.1");
        if(!(n[0] > 0.0)){
            throw new IllegalArgumentException("'log' needs positive numbers (it works on the logarithm), got " + format(n[0]));
        }
        if(!(n[0] < n[1])){
            throw new IllegalArgumentException("'log' needs lo < hi, got " + format(n[0]) + " and " + format(n[1]));
        }
        return new ParamSpec(Kind.LOG, null, n[0], n[1]);
    }

    private static ParamSpec parseInt(String rest){
        double[] n = numbers(rest, 2, "int", "lo hi, for example: int 1 10");
        if(!NumberText.isWhole(n[0]) || !NumberText.isWhole(n[1])){
            throw new IllegalArgumentException("'int' needs whole numbers, got " + format(n[0]) + " and " + format(n[1]));
        }
        if(n[0] > n[1]){
            throw new IllegalArgumentException("'int' starts at " + format(n[0]) + " but ends at " + format(n[1]));
        }
        if(Math.abs(n[0]) > 1e9 || Math.abs(n[1]) > 1e9){
            throw new IllegalArgumentException("'int' only supports numbers up to 1000000000");
        }
        return new ParamSpec(Kind.INT, null, n[0], n[1]);
    }

    private static double[] numbers(String text, int count, String kind, String usage){
        String[] parts = text.isEmpty() ? new String[0] : text.split("\\s+");
        if(parts.length != count){
            throw new IllegalArgumentException("'" + kind + "' needs " + count + " numbers (" + usage + "), but got " + parts.length);
        }
        double[] result = new double[count];
        for(int i = 0; i < count; i++){
            result[i] = NumberText.parse(parts[i]);
            if(Double.isNaN(result[i])){
                throw new IllegalArgumentException("'" + parts[i] + "' is not a number (in '" + kind + "')");
            }
        }
        return result;
    }

    public Kind getKind(){
        return kind;
    }

    public boolean isFinite(){
        return values != null;
    }

    public int size(){
        if(values == null){
            throw new IllegalStateException("a '" + kind.name().toLowerCase(Locale.ROOT) + "' specification has endlessly many values");
        }
        return values.size();
    }

    public List<String> values(){
        if(values == null){
            throw new IllegalStateException("a '" + kind.name().toLowerCase(Locale.ROOT) + "' specification has endlessly many values");
        }
        return new ArrayList<>(values);
    }

    public List<String> probeValues(){
        if(isFinite()){
            return values();
        }
        if(kind == Kind.INT){
            return Arrays.asList(String.valueOf((long) low), String.valueOf((long) high));
        }
        return Arrays.asList(format(low), format(high));
    }

    public String sample(Random rng){
        switch(kind){
            case GRID:
            case RANGE:
                return values.get(rng.nextInt(values.size()));
            case UNIFORM:
                return format(low + rng.nextDouble() * (high - low));
            case LOG:

                double logLow = Math.log(low);
                double logHigh = Math.log(high);
                return format(Math.exp(logLow + rng.nextDouble() * (logHigh - logLow)));
            default:
                long span = (long) high - (long) low + 1;
                return Long.toString((long) low + (long) (rng.nextDouble() * span));
        }
    }

    public static String format(double value){
        if(value == 0.0){
            return "0";
        }
        return new BigDecimal(value).round(new MathContext(4)).stripTrailingZeros().toPlainString();
    }

    public String describe(){
        switch(kind){
            case GRID:
                return "grid " + String.join(" | ", values);
            case RANGE:
                return "range " + values.get(0) + " to " + values.get(values.size() - 1) + " (" + values.size() + " values)";
            case UNIFORM:
                return "uniform " + format(low) + " " + format(high);
            case LOG:
                return "log " + format(low) + " " + format(high);
            default:
                return "int " + (long) low + " " + (long) high;
        }
    }
}

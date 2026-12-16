package neuralforge.data;

import neuralforge.preprocess.Imputer;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public class DataOptions{

    private final Set<String> extraMissing = new HashSet<>();

    private final Set<String> categoricalColumns = new HashSet<>();
    private final Set<String> numericColumns = new HashSet<>();

    private final Set<String> ignoredColumns = new LinkedHashSet<>();

    private Imputer.Strategy imputation = Imputer.Strategy.MEDIAN;

    private boolean missingIndicators = false;
    private boolean scale = true;

    private boolean ignoreCase = true;

    private boolean badNumbersAsMissing = false;

    private boolean forceClassification = false;

    private double maxMissingFraction = 0.5;

    private int maxCategories = 20;

    private int maxClasses = 20;

    private double testFraction = 0.2;
    private long seed = 42;

    public DataOptions missingToken(String token){
        if(token == null){
            throw new IllegalArgumentException("a missing-value token cannot be null");
        }
        extraMissing.add(token.trim().toLowerCase(Locale.ROOT));
        return this;
    }

    public DataOptions categorical(String... columnNames){
        for(String name : columnNames){
            categoricalColumns.add(name);
        }
        return this;
    }

    public DataOptions numeric(String... columnNames){
        for(String name : columnNames){
            numericColumns.add(name);
        }
        return this;
    }

    public DataOptions ignore(String... columnNames){
        for(String name : columnNames){
            ignoredColumns.add(name);
        }
        return this;
    }

    public DataOptions imputation(Imputer.Strategy strategy){
        if(strategy == null){
            throw new IllegalArgumentException("choose an imputation strategy");
        }
        this.imputation = strategy;
        return this;
    }

    public DataOptions missingIndicators(boolean on){
        this.missingIndicators = on;
        return this;
    }

    public DataOptions scale(boolean on){
        this.scale = on;
        return this;
    }

    public DataOptions ignoreCase(boolean on){
        this.ignoreCase = on;
        return this;
    }

    public DataOptions badNumbersAsMissing(boolean on){
        this.badNumbersAsMissing = on;
        return this;
    }

    public DataOptions forceClassification(boolean on){
        this.forceClassification = on;
        return this;
    }

    public DataOptions maxMissingFraction(double fraction){
        if(!(fraction > 0.0 && fraction <= 1.0)){
            throw new IllegalArgumentException("maxMissingFraction must be in (0, 1], got " + fraction);
        }
        this.maxMissingFraction = fraction;
        return this;
    }

    public DataOptions maxCategories(int count){
        if(count < 2){
            throw new IllegalArgumentException("maxCategories must be at least 2, got " + count);
        }
        this.maxCategories = count;
        return this;
    }

    public DataOptions maxClasses(int count){
        if(count < 2){
            throw new IllegalArgumentException("maxClasses must be at least 2, got " + count);
        }
        this.maxClasses = count;
        return this;
    }

    public DataOptions testFraction(double fraction){
        if(!(fraction > 0.0 && fraction < 1.0)){
            throw new IllegalArgumentException("testFraction must be between 0 and 1, got " + fraction);
        }
        this.testFraction = fraction;
        return this;
    }

    public DataOptions seed(long seed){
        this.seed = seed;
        return this;
    }

    public List<String> getExtraMissingTokens(){
        List<String> tokens = new java.util.ArrayList<>(extraMissing);
        java.util.Collections.sort(tokens);
        return tokens;
    }

    public boolean isMissing(String text){
        return MissingValues.isMissing(text, extraMissing);
    }

    public String normalize(String text){
        String trimmed = text.trim();
        return ignoreCase ? trimmed.toLowerCase(Locale.ROOT) : trimmed;
    }

    public boolean isForcedCategorical(String name){
        return categoricalColumns.contains(name);
    }

    public boolean isForcedNumeric(String name){
        return numericColumns.contains(name);
    }

    public boolean isIgnored(String name){
        return ignoredColumns.contains(name);
    }

    public void checkColumns(String[] header, String targetName){
        List<String> names = Arrays.asList(header);
        checkExist("categorical", categoricalColumns, names);
        checkExist("numeric", numericColumns, names);
        checkExist("ignore", ignoredColumns, names);

        if(ignoredColumns.contains(targetName)){
            throw new DataFormatException("the target column '" + targetName + "' is in data.ignore. The target cannot be ignored, it is what the model learns");
        }
        for(String name : ignoredColumns){
            if(categoricalColumns.contains(name) || numericColumns.contains(name)){
                throw new DataFormatException("the column '" + name + "' is in data.ignore and also in data.categorical or data.numeric. "
                    + "An ignored column is not used at all, so it cannot be given a type");
            }
        }
    }

    private static void checkExist(String setting, Set<String> wanted, List<String> header){
        for(String name : wanted){
            if(!header.contains(name)){
                throw new DataFormatException("data." + setting + " names a column that does not exist: '" + name + "'. The columns are " + header
                    + ". Column names must be written exactly as in the header of the file");
            }
        }
    }

    public Imputer.Strategy getImputation(){
        return imputation;
    }

    public boolean hasMissingIndicators(){
        return missingIndicators;
    }

    public boolean isScaling(){
        return scale;
    }

    public boolean isIgnoringCase(){
        return ignoreCase;
    }

    public boolean isBadNumbersAsMissing(){
        return badNumbersAsMissing;
    }

    public boolean isForcingClassification(){
        return forceClassification;
    }

    public double getMaxMissingFraction(){
        return maxMissingFraction;
    }

    public int getMaxCategories(){
        return maxCategories;
    }

    public int getMaxClasses(){
        return maxClasses;
    }

    public double getTestFraction(){
        return testFraction;
    }

    public long getSeed(){
        return seed;
    }
}

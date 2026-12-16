package neuralforge.search;

import neuralforge.cli.ConfigException;
import neuralforge.cli.ConfigFile;
import neuralforge.cli.RunConfig;
import neuralforge.cli.Suggestions;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class SearchConfig{

    public enum Mode{
        GRID,
        RANDOM
    }

    private static final List<String> SEARCH_KEYS = Arrays.asList("search.mode", "search.folds", "search.trials", "search.seed", "search.metric",
        "search.refit", "search.max_grid", "search.report", "search.best_config");

    private final ConfigFile base;
    private final RunConfig baseRun;
    private final SearchSpace space;
    private Mode mode = Mode.RANDOM;
    private int folds = 5;
    private int trials = 20;
    private long seed = 42;
    private Metric metric = Metric.ACCURACY;
    private boolean refit = true;
    private int maxGrid = 200;
    private String reportPath = null;
    private String bestConfigPath = null;

    private SearchConfig(ConfigFile base, RunConfig baseRun, SearchSpace space){
        this.base = base;
        this.baseRun = baseRun;
        this.space = space;
    }

    public static SearchConfig fromFile(String path, List<String> overrides){
        ConfigFile file = ConfigFile.read(path);
        for(String assignment : overrides){
            file.override(assignment);
        }
        return fromConfigFile(file);
    }

    public static SearchConfig fromText(String text, String sourceName){
        return fromConfigFile(ConfigFile.parse(text, sourceName));
    }

    public static SearchConfig fromConfigFile(ConfigFile file){
        ConfigFile baseFile = file.without("search.", "space.");
        RunConfig baseRun = RunConfig.fromConfigFile(baseFile);

        SearchSpace space = new SearchSpace();
        SearchConfig config = new SearchConfig(baseFile, baseRun, space);

        for(ConfigFile.Entry entry : file.entriesWithPrefix("search.")){
            config.readSearchSetting(entry);
        }

        for(ConfigFile.Entry entry : file.entriesWithPrefix("space.")){
            String key = entry.getKey().substring("space.".length());
            checkSearchable(key, entry);
            ParamSpec spec;
            try{
                spec = ParamSpec.parse(entry.getValue());
            }catch(IllegalArgumentException e){
                throw new ConfigException(entry.getWhere() + ": " + entry.getKey() + ": " + e.getMessage());
            }
            if(config.mode == Mode.GRID && !spec.isFinite()){
                throw new ConfigException(entry.getWhere() + ": " + entry.getKey() + " uses '" + spec.getKind().name().toLowerCase(Locale.ROOT)
                    + "', which has endlessly many values, so grid search cannot try them all. Give the values to try, for example "
                    + "'grid 0.001 | 0.01 | 0.1' or 'range lo hi step', or set search.mode = random");
            }

            for(String value : spec.probeValues()){
                RunConfig.checkSetting(key, value, entry.getWhere());
            }
            space.add(key, spec);
        }

        if(space.isEmpty()){
            throw new ConfigException(file.getSource() + ": there is nothing to search. Add a [space] section with a line for every setting "
                + "to search, for example 'train.learning_rate = log 0.0003 0.03'");
        }
        if(config.mode == Mode.GRID && space.gridSize() > config.maxGrid){
            throw new ConfigException(file.getSource() + ": the grid has " + space.gridSize() + " combinations, more than search.max_grid ("
                + config.maxGrid + "). Search fewer values, use search.mode = random, or raise search.max_grid");
        }
        return config;
    }

    private void readSearchSetting(ConfigFile.Entry e){
        String key = e.getKey();
        switch(key){
            case "search.mode":
                String text = e.getValue().toLowerCase(Locale.ROOT);
                if(text.equals("grid")){
                    mode = Mode.GRID;
                }else if(text.equals("random")){
                    mode = Mode.RANDOM;
                }else{
                    throw new ConfigException(e.getWhere() + ": search.mode must be grid or random, got '" + e.getValue() + "'");
                }
                break;
            case "search.folds":
                folds = integer(e, 2, 20);
                break;
            case "search.trials":
                trials = integer(e, 1, 1000);
                break;
            case "search.seed":
                try{
                    seed = Long.parseLong(e.getValue());
                }catch(NumberFormatException ex){
                    throw new ConfigException(e.getWhere() + ": search.seed must be a whole number, got '" + e.getValue() + "'");
                }
                break;
            case "search.metric":
                try{
                    metric = Metric.parse(e.getValue());
                }catch(IllegalArgumentException ex){
                    throw new ConfigException(e.getWhere() + ": search.metric must be one of " + Metric.labels() + ", got '" + e.getValue() + "'"
                        + Suggestions.hint(e.getValue(), Metric.labels()));
                }
                break;
            case "search.refit":
                refit = bool(e);
                break;
            case "search.max_grid":
                maxGrid = integer(e, 1, 1000000);
                break;
            case "search.report":
                reportPath = nonEmpty(e);
                break;
            case "search.best_config":
                bestConfigPath = nonEmpty(e);
                break;
            default:
                throw new ConfigException(e.getWhere() + ": unknown search setting '" + key + "'" + Suggestions.hint(key, SEARCH_KEYS));
        }
    }

    private static void checkSearchable(String key, ConfigFile.Entry entry){
        if(key.startsWith("data.")){
            throw new ConfigException(entry.getWhere() + ": " + entry.getKey() + " cannot be searched. The data is prepared once for the whole "
                + "search, because scores of candidates that saw differently prepared data could not be compared. Run separate searches instead");
        }
        if(key.startsWith("output.")){
            throw new ConfigException(entry.getWhere() + ": " + entry.getKey() + " cannot be searched, it only says where results are saved");
        }
        List<String> searchable = new ArrayList<>();
        for(String name : RunConfig.settingNames()){
            if(name.startsWith("model.") || name.startsWith("train.")){
                searchable.add(name);
            }
        }
        if(!searchable.contains(key)){
            throw new ConfigException(entry.getWhere() + ": unknown setting '" + key + "' in the search space" + Suggestions.hint(key, searchable)
                + ". Settings that can be searched are the ones of [model] and [train]");
        }
    }

    private static int integer(ConfigFile.Entry e, int min, int max){
        try{
            int value = Integer.parseInt(e.getValue());
            if(value < min || value > max){
                throw new ConfigException(e.getWhere() + ": " + e.getKey() + " must be between " + min + " and " + max + ", got '" + e.getValue() + "'");
            }
            return value;
        }catch(NumberFormatException ex){
            throw new ConfigException(e.getWhere() + ": " + e.getKey() + " must be a whole number, got '" + e.getValue() + "'");
        }
    }

    private static boolean bool(ConfigFile.Entry e){
        String text = e.getValue().toLowerCase(Locale.ROOT);
        if(text.equals("true") || text.equals("yes") || text.equals("on") || text.equals("1")){
            return true;
        }
        if(text.equals("false") || text.equals("no") || text.equals("off") || text.equals("0")){
            return false;
        }
        throw new ConfigException(e.getWhere() + ": " + e.getKey() + " must be true or false, got '" + e.getValue() + "'");
    }

    private static String nonEmpty(ConfigFile.Entry e){
        if(e.getValue().isEmpty()){
            throw new ConfigException(e.getWhere() + ": " + e.getKey() + " must not be empty");
        }
        return e.getValue();
    }

    public RunConfig candidateConfig(Map<String, String> candidate){
        return RunConfig.fromConfigFile(candidateFile(candidate));
    }

    public ConfigFile candidateFile(Map<String, String> candidate){
        ConfigFile file = base.copy();
        for(Map.Entry<String, String> entry : candidate.entrySet()){
            file.set(entry.getKey(), entry.getValue(), "search candidate " + entry.getKey());
        }
        return file;
    }

    public static String template(){
        return String.join("\n",
            "# ---- hyperparameter search: these sections turn the run above into a search ----",
            "# Use it with:  search this.cfg",
            "",
            "[search]",
            "mode = random                       # random (try some candidates) or grid (try every combination)",
            "folds = 5                           # cross-validation: the training rows are split into this many parts",
            "trials = 20                         # random search: how many candidates",
            "seed = 42                           # makes the folds and the random candidates reproducible",
            "metric = accuracy                   # what to maximize: accuracy, macro_f1, or loss (minimized)",
            "refit = true                        # train the best candidate on all training rows, test it and save it",
            "max_grid = 200                      # grid search: refuse a grid with more combinations than this",
            "# report = results/search.csv       # every candidate with its scores, as a table",
            "# best_config = configs/best.cfg    # the best candidate as a config file for the train command",
            "",
            "[space]",
            "# One line per setting. Only settings of [model] and [train] can be searched.",
            "# grid a | b | c    explicit values      range lo hi step   lo, lo+step, ... hi",
            "# uniform lo hi     random number        log lo hi          random on a log scale (for rates)",
            "# int lo hi         random whole number  (uniform, log and int need random search)",
            "train.learning_rate = log 0.0003 0.03",
            "model.hidden = grid 8 | 16 | 32 | 32, 16",
            "model.dropout = uniform 0 0.4",
            "");
    }

    public ConfigFile getBaseFile(){
        return base;
    }

    public RunConfig getBaseRun(){
        return baseRun;
    }

    public SearchSpace getSpace(){
        return space;
    }

    public Mode getMode(){
        return mode;
    }

    public int getFolds(){
        return folds;
    }

    public int getTrials(){
        return trials;
    }

    public long getSeed(){
        return seed;
    }

    public Metric getMetric(){
        return metric;
    }

    public boolean isRefit(){
        return refit;
    }

    public int getMaxGrid(){
        return maxGrid;
    }

    public String getReportPath(){
        return reportPath;
    }

    public String getBestConfigPath(){
        return bestConfigPath;
    }
}

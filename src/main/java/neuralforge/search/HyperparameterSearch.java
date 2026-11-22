package neuralforge.search;

import neuralforge.cli.ConfigException;
import neuralforge.cli.RunConfig;
import neuralforge.cli.TrainingRun;
import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import neuralforge.data.CsvWriter;
import neuralforge.data.DataReport;
import neuralforge.data.Dataset;
import neuralforge.data.LabeledRows;
import neuralforge.data.TablePreprocessor;
import neuralforge.data.TableProfiler;
import neuralforge.io.ModelBundle;
import neuralforge.io.TextFile;
import neuralforge.math.Matrix;
import neuralforge.metrics.ConfusionMatrix;
import neuralforge.training.Evaluation;
import java.io.PrintStream;
import java.io.StringWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public final class HyperparameterSearch{

    public static class Candidate{

        private final int index;
        private final Map<String, String> params;
        private CrossValidator.Summary summary;
        private String error;
        private double seconds;
        private int rank;

        Candidate(int index, Map<String, String> params){
            this.index = index;
            this.params = params;
        }

        public int getIndex(){
            return index;
        }

        public Map<String, String> getParams(){
            return new LinkedHashMap<>(params);
        }

        public CrossValidator.Summary getSummary(){
            return summary;
        }

        public String getError(){
            return error;
        }

        public double getSeconds(){
            return seconds;
        }

        public int getRank(){
            return rank;
        }

        public boolean isValid(){
            return summary != null;
        }

        public String describe(){
            return HyperparameterSearch.describe(params);
        }
    }

    public static class Result{

        private final SearchConfig config;
        private final List<Candidate> all;
        private final List<Candidate> ranked;
        private final int foldCount;
        private double testAccuracy = Double.NaN;
        private double testMacroF1 = Double.NaN;
        private double testLoss = Double.NaN;
        private double baselineAccuracy = Double.NaN;
        private int testRows;
        private int trainRows;
        private String modelPath;
        private String reportPath;
        private String bestConfigPath;

        Result(SearchConfig config, List<Candidate> all, List<Candidate> ranked, int foldCount){
            this.config = config;
            this.all = all;
            this.ranked = ranked;
            this.foldCount = foldCount;
        }

        public SearchConfig getConfig(){
            return config;
        }

        public List<Candidate> getAll(){
            return new ArrayList<>(all);
        }

        public List<Candidate> getRanked(){
            return new ArrayList<>(ranked);
        }

        public List<Candidate> getInvalid(){
            List<Candidate> invalid = new ArrayList<>();
            for(Candidate candidate : all){
                if(!candidate.isValid()){
                    invalid.add(candidate);
                }
            }
            return invalid;
        }

        public Candidate getBest(){
            return ranked.get(0);
        }

        public int getFoldCount(){
            return foldCount;
        }

        public boolean wasRefit(){
            return modelPath != null;
        }

        public double getTestAccuracy(){
            return testAccuracy;
        }

        public double getTestMacroF1(){
            return testMacroF1;
        }

        public double getTestLoss(){
            return testLoss;
        }

        public double getBaselineAccuracy(){
            return baselineAccuracy;
        }

        public int getTestRows(){
            return testRows;
        }

        public int getTrainRows(){
            return trainRows;
        }

        public String getModelPath(){
            return modelPath;
        }

        public String getReportPath(){
            return reportPath;
        }

        public String getBestConfigPath(){
            return bestConfigPath;
        }
    }

    private HyperparameterSearch(){
    }

    public static String describe(Map<String, String> params){
        StringBuilder sb = new StringBuilder();
        for(Map.Entry<String, String> entry : params.entrySet()){
            if(sb.length() > 0){
                sb.append("; ");
            }
            sb.append(entry.getKey()).append("=").append(entry.getValue());
        }
        return sb.toString();
    }

    public static List<Map<String, String>> candidates(SearchConfig config){
        SearchSpace space = config.getSpace();
        if(config.getMode() == SearchConfig.Mode.GRID){
            return space.grid();
        }
        return space.random(config.getTrials(), config.getSeed());
    }

    public static Result run(SearchConfig config, PrintStream out){
        return run(config, out, 5);
    }

    public static Result run(SearchConfig config, PrintStream out, int top){
        RunConfig base = config.getBaseRun();
        Metric metric = config.getMetric();

        DataReport report = new DataReport();
        CsvTable table = CsvReader.readAuto(base.getDataFile(), true);
        int target = base.getTarget() == null ? -1 : table.columnIndex(base.getTarget());
        LabeledRows labeled = LabeledRows.of(table, target, base.toDataOptions(), report);
        int[][] split = labeled.split(base.getTestFraction(), base.getDataSeed());
        int[] trainRows = split[0];
        int[] testRows = split[1];

        out.println("data preparation:");
        out.print(report.format());
        out.println("  " + trainRows.length + " training rows for the search, " + testRows.length + " test rows kept aside");
        warnAboutSmallClasses(labeled, trainRows, config.getFolds(), out);
        out.println();

        List<Map<String, String>> drawn = candidates(config);
        out.println(String.format(Locale.US, "%s search: %d candidates x %d folds = %d trainings, scored by %s",
            config.getMode().name().toLowerCase(Locale.ROOT), drawn.size(), config.getFolds(), drawn.size() * config.getFolds(), metric.label()));
        if(config.getMode() == SearchConfig.Mode.RANDOM && drawn.size() < config.getTrials()){
            out.println("  (the search space only holds " + drawn.size() + " different candidates)");
        }
        out.println();

        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, config.getFolds(), config.getSeed());

        List<Candidate> all = new ArrayList<>();
        for(int i = 0; i < drawn.size(); i++){
            Candidate candidate = new Candidate(i + 1, drawn.get(i));
            all.add(candidate);
            String label = String.format(Locale.US, "[%d/%d] %s", i + 1, drawn.size(), candidate.describe());

            long start = System.nanoTime();
            RunConfig runConfig;
            try{
                runConfig = config.candidateConfig(candidate.params);
            }catch(ConfigException e){

                candidate.error = e.getMessage();
                out.println(label + "  -> skipped: " + e.getMessage());
                continue;
            }
            candidate.summary = CrossValidator.evaluate(folds, runConfig);
            candidate.seconds = (System.nanoTime() - start) / 1e9;
            out.println(String.format(Locale.US, "%s  -> %s %.4f +- %.4f  (%.1fs)", label, metric.label(),
                candidate.summary.mean(metric), candidate.summary.std(metric), candidate.seconds));
        }

        List<Candidate> ranked = new ArrayList<>();
        for(Candidate candidate : all){
            if(candidate.isValid()){
                ranked.add(candidate);
            }
        }
        if(ranked.isEmpty()){
            throw new ConfigException("none of the " + all.size() + " candidates was valid, so there is nothing to choose from. The first problem was: "
                + all.get(0).error);
        }
        Collections.sort(ranked, ranking(metric));
        for(int i = 0; i < ranked.size(); i++){
            ranked.get(i).rank = i + 1;
        }

        Result result = new Result(config, all, ranked, config.getFolds());
        result.trainRows = trainRows.length;
        result.testRows = testRows.length;

        out.println();
        out.print(formatRanking(result, top));

        Candidate best = result.getBest();
        RunConfig bestConfig = config.candidateConfig(best.params);
        if(config.isRefit()){
            refit(config, bestConfig, labeled, trainRows, testRows, result, out);
        }

        if(config.getReportPath() != null){
            TextFile.write(config.getReportPath(), reportCsv(result));
            result.reportPath = config.getReportPath();
            out.println("report with all candidates written to " + config.getReportPath());
        }
        if(config.getBestConfigPath() != null){
            TextFile.write(config.getBestConfigPath(), bestConfigText(config, best));
            result.bestConfigPath = config.getBestConfigPath();
            out.println("best settings written to " + config.getBestConfigPath() + " (use it with: train " + config.getBestConfigPath() + ")");
        }
        return result;
    }

    private static Comparator<Candidate> ranking(final Metric metric){
        return new Comparator<Candidate>(){
            @Override
            public int compare(Candidate a, Candidate b){
                double meanA = a.summary.mean(metric);
                double meanB = b.summary.mean(metric);
                if(metric.isBetter(meanA, meanB)){
                    return -1;
                }
                if(metric.isBetter(meanB, meanA)){
                    return 1;
                }
                int bySpread = Double.compare(a.summary.std(metric), b.summary.std(metric));
                if(bySpread != 0){
                    return bySpread;
                }
                return Integer.compare(a.index, b.index);
            }
        };
    }

    private static void refit(SearchConfig config, RunConfig bestConfig, LabeledRows labeled, int[] trainRows, int[] testRows, Result result, PrintStream out){
        Candidate best = result.getBest();
        out.println();
        out.println("best candidate #" + best.index + ": " + best.describe());
        out.println("training it on all " + trainRows.length + " training rows, then testing it once on the " + testRows.length + " test rows");

        TablePreprocessor preprocessor = new TablePreprocessor(labeled.getOptions());
        preprocessor.fit(labeled.getTable(), trainRows, labeled.getTargetIndex(), labeled.getProfiles(), new DataReport());
        Matrix trainFeatures = preprocessor.transform(labeled.getTable(), trainRows, null, "training rows");
        Matrix testFeatures = preprocessor.transform(labeled.getTable(), testRows, null, "test rows");
        String[] classNames = labeled.getClassNames();
        Dataset train = new Dataset(trainFeatures, labeled.labelsOf(trainRows), classNames);
        Dataset test = new Dataset(testFeatures, labeled.labelsOf(testRows), classNames);

        PrintStream previous = System.out;
        System.setOut(out);
        TrainingRun.Fitted fitted;
        try{
            fitted = TrainingRun.fit(bestConfig, train, test, bestConfig.getPrintEvery(), null);
        }finally{
            System.setOut(previous);
        }

        Evaluation evaluation = fitted.getTrainer().evaluate(test);
        ConfusionMatrix matrix = ConfusionMatrix.of(test.getLabels(), evaluation.getPredictions(), test.classCount());
        int biggest = 0;
        for(int count : test.classCounts()){
            biggest = Math.max(biggest, count);
        }
        result.testAccuracy = evaluation.getAccuracy();
        result.testMacroF1 = matrix.macroF1();
        result.testLoss = evaluation.getLoss();
        result.baselineAccuracy = (double) biggest / test.size();

        out.print(matrix.format(classNames));
        out.print(matrix.report(classNames));
        double cv = best.summary.mean(config.getMetric());
        out.println(String.format(Locale.US, "test accuracy %.2f%% (always answering the most common class would give %.2f%%)",
            100 * result.testAccuracy, 100 * result.baselineAccuracy));
        out.println(String.format(Locale.US, "cross-validation said %s %.4f +- %.4f, the test said %.4f", config.getMetric().label(), cv,
            best.summary.std(config.getMetric()), testValue(config.getMetric(), result)));
        out.println("On average the cross-validation score of the best candidate is a bit too good, because it was chosen for having a good score. "
            + "A test of only " + test.size() + " rows can also differ by chance, in either direction");

        Map<String, String> notes = new LinkedHashMap<>();
        notes.put("trained_on", config.getBaseRun().getDataFile());
        notes.put("search", config.getMode().name().toLowerCase(Locale.ROOT) + ", " + result.all.size() + " candidates, " + config.getFolds() + " folds, metric " + config.getMetric().label());
        notes.put("best_settings", best.describe());
        notes.put("cv_score", String.format(Locale.US, "%.4f +- %.4f", cv, best.summary.std(config.getMetric())));
        notes.put("test_accuracy", String.format(Locale.US, "%.4f", result.testAccuracy));
        notes.put("test_loss", String.format(Locale.US, "%.4f", result.testLoss));
        notes.put("test_rows", String.valueOf(test.size()));
        new ModelBundle(fitted.getNetwork(), preprocessor, classNames, labeled.getTargetName(), labeled.isNumericTarget(), labeled.getTask(), notes)
            .save(bestConfig.getModelPath());
        result.modelPath = bestConfig.getModelPath();
        out.println("model saved to " + bestConfig.getModelPath() + " and " + ModelBundle.preprocessorPath(bestConfig.getModelPath()));
    }

    private static double testValue(Metric metric, Result result){
        switch(metric){
            case ACCURACY:
                return result.testAccuracy;
            case MACRO_F1:
                return result.testMacroF1;
            default:
                return result.testLoss;
        }
    }

    private static void warnAboutSmallClasses(LabeledRows labeled, int[] trainRows, int folds, PrintStream out){
        int[] counts = new int[labeled.classCount()];
        for(int label : labeled.labelsOf(trainRows)){
            counts[label]++;
        }
        String[] names = labeled.getClassNames();
        for(int c = 0; c < counts.length; c++){
            if(counts[c] < folds){
                out.println("  warning: class '" + names[c] + "' has only " + counts[c] + " training rows, fewer than the " + folds
                    + " folds, so some validation folds will not contain it");
            }
        }
    }

    public static String formatRanking(Result result, int top){
        Metric metric = result.getConfig().getMetric();
        StringBuilder sb = new StringBuilder();
        int shown = Math.min(top, result.ranked.size());
        sb.append(String.format(Locale.US, "top %d of %d candidates (%d folds, ranked by %s, mean +- spread over the folds):\n",
            shown, result.ranked.size(), result.foldCount, metric.label()));
        sb.append(String.format("%4s %4s  %-16s %-16s %-16s  %s\n", "rank", "no.", "accuracy", "macro_f1", "loss", "settings"));
        for(int i = 0; i < shown; i++){
            Candidate c = result.ranked.get(i);
            sb.append(String.format(Locale.US, "%4d %4d  %-16s %-16s %-16s  %s\n", c.rank, c.index,
                scoreText(c, Metric.ACCURACY), scoreText(c, Metric.MACRO_F1), scoreText(c, Metric.LOSS), c.describe()));
        }
        List<Candidate> invalid = result.getInvalid();
        if(!invalid.isEmpty()){
            sb.append(invalid.size()).append(" candidate(s) were skipped because their settings do not work together\n");
        }
        return sb.toString();
    }

    private static String scoreText(Candidate candidate, Metric metric){
        return String.format(Locale.US, "%.4f +- %.4f", candidate.summary.mean(metric), candidate.summary.std(metric));
    }

    public static String reportCsv(Result result){
        List<String> keys = result.config.getSpace().keys();
        List<String> header = new ArrayList<>();
        header.add("rank");
        header.add("candidate");
        header.addAll(keys);
        for(Metric metric : Metric.values()){
            header.add(metric.label() + "_mean");
            header.add(metric.label() + "_std");
        }
        header.add("seconds");
        header.add("error");

        StringWriter text = new StringWriter();
        try{
            CsvWriter.writeRow(text, header.toArray(new String[0]), ',');
            List<Candidate> order = new ArrayList<>(result.ranked);
            order.addAll(result.getInvalid());
            for(Candidate c : order){
                List<String> row = new ArrayList<>();
                row.add(c.isValid() ? String.valueOf(c.rank) : "");
                row.add(String.valueOf(c.index));
                for(String key : keys){
                    row.add(c.params.get(key));
                }
                for(Metric metric : Metric.values()){
                    row.add(c.isValid() ? String.format(Locale.US, "%.6f", c.summary.mean(metric)) : "");
                    row.add(c.isValid() ? String.format(Locale.US, "%.6f", c.summary.std(metric)) : "");
                }
                row.add(c.isValid() ? String.format(Locale.US, "%.2f", c.seconds) : "");
                row.add(c.error == null ? "" : c.error);
                CsvWriter.writeRow(text, row.toArray(new String[0]), ',');
            }
        }catch(IOException e){
            throw new IllegalStateException(e);
        }
        return text.toString();
    }

    private static String bestConfigText(SearchConfig config, Candidate best){
        StringBuilder sb = new StringBuilder();
        sb.append("# The best candidate of a hyperparameter search (candidate ").append(best.index).append(": ").append(best.describe()).append(")\n");
        sb.append("# Use it with: train <this file>\n\n");
        sb.append(config.candidateFile(best.params).toText());
        return sb.toString();
    }
}

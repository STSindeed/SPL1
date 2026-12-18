package neuralforge.experiment;

import neuralforge.cli.RunConfig;
import neuralforge.cli.TrainingRun;
import neuralforge.data.CsvWriter;
import neuralforge.data.Dataset;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

public class DatasetSuite{

    public static class Entry{

        private final String name;
        private int rows;
        private int features;
        private int classes;
        private double baseline;
        private double accuracy;
        private double macroF1;
        private int epochs;
        private double seconds;
        private String error;

        Entry(String name){
            this.name = name;
        }

        public String getName(){
            return name;
        }

        public int getRows(){
            return rows;
        }

        public int getFeatures(){
            return features;
        }

        public int getClasses(){
            return classes;
        }

        public double getBaseline(){
            return baseline;
        }

        public double getAccuracy(){
            return accuracy;
        }

        public double getMacroF1(){
            return macroF1;
        }

        public int getEpochs(){
            return epochs;
        }

        public double getSeconds(){
            return seconds;
        }

        public String getError(){
            return error;
        }

        public boolean failed(){
            return error != null;
        }

        public double gainOverBaseline(){
            return 100 * (accuracy - baseline);
        }
    }

    private DatasetSuite(){
    }

    public static List<Entry> run(String configFolder, String modelFolder, PrintStream progress){
        List<Path> configs = listConfigs(configFolder);
        if(configs.isEmpty()){
            throw new IllegalArgumentException("there is no .cfg file in " + configFolder + ", a suite needs one run config per data set");
        }

        PrintStream quiet = new PrintStream(OutputStream.nullOutputStream());

        List<Entry> entries = new ArrayList<>();
        for(Path path : configs){
            String fileName = path.getFileName().toString();
            Entry entry = new Entry(fileName.substring(0, fileName.length() - ".cfg".length()));

            long start = System.nanoTime();
            try{
                RunConfig config = RunConfig.fromFile(path.toString(), Arrays.asList(
                    "output.model=" + modelFolder + "/" + entry.name + ".nfm", "train.print_every=0"));
                TrainingRun.Result result = TrainingRun.run(config, quiet);

                Dataset train = result.getData().getTrain();
                Dataset test = result.getData().getTest();
                entry.rows = train.size() + test.size();
                entry.features = train.featureCount();
                entry.classes = test.classCount();
                entry.baseline = result.getBaselineAccuracy();
                entry.accuracy = result.getTestAccuracy();
                entry.macroF1 = result.getMatrix().macroF1();
                entry.epochs = result.getEpochsRun();
            }catch(RuntimeException e){
                entry.error = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
            }
            entry.seconds = (System.nanoTime() - start) / 1e9;

            if(progress != null){
                progress.println("  " + entry.name + (entry.failed() ? " FAILED" : String.format(Locale.US, " %.1f%%", 100 * entry.accuracy)));
            }
            entries.add(entry);
        }
        return entries;
    }

    private static List<Path> listConfigs(String folder){
        File[] files = new File(folder).listFiles((dir, name) -> name.toLowerCase(Locale.ROOT).endsWith(".cfg"));
        if(files == null){
            throw new IllegalArgumentException("the suite folder " + folder + " was not found");
        }
        Arrays.sort(files);
        List<Path> paths = new ArrayList<>();
        for(File file : files){
            paths.add(file.toPath());
        }
        return paths;
    }

    public static String format(List<Entry> entries){
        int nameWidth = "dataset".length();
        for(Entry entry : entries){
            nameWidth = Math.max(nameWidth, entry.name.length());
        }

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "%-" + nameWidth + "s  %6s  %8s  %7s  %8s  %8s  %8s  %6s  %7s\n",
            "dataset", "rows", "features", "classes", "baseline", "accuracy", "macro f1", "epochs", "seconds"));

        int better = 0;
        int failed = 0;
        for(Entry entry : entries){
            if(entry.failed()){
                failed++;
                sb.append(String.format(Locale.US, "%-" + nameWidth + "s  FAILED: %s\n", entry.name, entry.error));
                continue;
            }
            if(entry.gainOverBaseline() >= 5.0){
                better++;
            }
            sb.append(String.format(Locale.US, "%-" + nameWidth + "s  %6d  %8d  %7d  %7.1f%%  %7.1f%%  %8.3f  %6d  %7.1f\n",
                entry.name, entry.rows, entry.features, entry.classes, 100 * entry.baseline, 100 * entry.accuracy, entry.macroF1,
                entry.epochs, entry.seconds));
        }

        sb.append(String.format(Locale.US, "%d data sets, %d better than the baseline by at least 5 points, %d failed\n", entries.size(), better, failed));
        return sb.toString();
    }

    public static void saveCsv(List<Entry> entries, String path){
        try{
            Path target = Paths.get(path);
            Path folder = target.toAbsolutePath().getParent();
            if(folder != null){
                Files.createDirectories(folder);
            }
            try(Writer out = new BufferedWriter(new OutputStreamWriter(Files.newOutputStream(target), StandardCharsets.UTF_8))){
                CsvWriter.writeRow(out, new String[]{"dataset", "rows", "features", "classes", "baseline", "accuracy", "macro_f1", "epochs", "seconds", "error"}, ',');
                for(Entry entry : entries){
                    CsvWriter.writeRow(out, new String[]{
                        entry.name,
                        String.valueOf(entry.rows),
                        String.valueOf(entry.features),
                        String.valueOf(entry.classes),
                        String.format(Locale.US, "%.4f", entry.baseline),
                        String.format(Locale.US, "%.4f", entry.accuracy),
                        String.format(Locale.US, "%.4f", entry.macroF1),
                        String.valueOf(entry.epochs),
                        String.format(Locale.US, "%.2f", entry.seconds),
                        entry.error == null ? "" : entry.error}, ',');
                }
            }
        }catch(IOException e){
            throw new IllegalArgumentException("could not write " + path + ": " + e.getMessage());
        }
    }
}

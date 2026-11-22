package neuralforge.io;

import neuralforge.TestCsv;
import neuralforge.activation.ReLU;
import neuralforge.activation.Softmax;
import neuralforge.data.DataFormatException;
import neuralforge.data.DataOptions;
import neuralforge.data.DataPipeline;
import neuralforge.data.PreparedData;
import neuralforge.data.TaskType;
import neuralforge.init.HeInitializer;
import neuralforge.init.XavierInitializer;
import neuralforge.layer.DenseLayer;
import neuralforge.network.NeuralNetwork;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import java.util.zip.CRC32;
import static neuralforge.TestHelper.*;

public class ModelBundleTest{

    public static void main(String[] args){
        testPreprocessorPath();
        testRoundTrip();
        testNotesWithOddText();
        testMissingFiles();
        testDamagedFile();
        testValidFileWithWrongContent();
        testMismatchedParts();
        testLabelLookup();
        finish();
    }

    private static PreparedData prepared(String label){
        String file = TestCsv.write(TestCsv.tempDir(), "d.csv", TestCsv.learnable(120, 3));
        return DataPipeline.loadByName(file, label, new DataOptions());
    }

    private static NeuralNetwork network(int inputs, int outputs){
        Random rng = new Random(5);
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(inputs, 6, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(6, outputs, new Softmax(), new XavierInitializer(), rng));
        return net;
    }

    private static ModelBundle bundle(PreparedData data, Map<String, String> notes){
        return ModelBundle.of(network(data.getTrain().featureCount(), data.getTrain().classCount()), data, notes);
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(DataFormatException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName() + ": " + e.getMessage();
        }
        return null;
    }

    private static long crc(List<String> lines){
        CRC32 crc = new CRC32();
        crc.update((String.join("\n", lines) + "\n").getBytes(StandardCharsets.UTF_8));
        return crc.getValue();
    }

    private static void rewrite(String modelPath, Function<List<String>, List<String>> change, boolean fixChecksum){
        try{
            Path file = Paths.get(ModelBundle.preprocessorPath(modelPath));
            List<String> lines = new ArrayList<>(Files.readAllLines(file, StandardCharsets.UTF_8));
            lines.remove(lines.size() - 1);
            List<String> changed = change.apply(lines);
            if(fixChecksum){
                changed.add("crc\t" + crc(changed));
            }else{
                changed.add("crc\t1");
            }
            Files.write(file, (String.join("\n", changed) + "\n").getBytes(StandardCharsets.UTF_8));
        }catch(IOException e){
            throw new RuntimeException(e);
        }
    }

    private static String freshModel(PreparedData data){
        Path dir = TestCsv.tempDir();
        String path = dir.resolve("m.nfm").toString();
        bundle(data, new LinkedHashMap<String, String>()).save(path);
        return path;
    }

    private static void testPreprocessorPath(){
        check("simple", ModelBundle.preprocessorPath("models/a.nfm").equals("models/a.nfp"));
        check("no folder", ModelBundle.preprocessorPath("a.nfm").equals("a.nfp"));
        check("two dots", ModelBundle.preprocessorPath("a.b.nfm").equals("a.b.nfp"));
        check("a dot in the folder name only", ModelBundle.preprocessorPath("dir.v2/model").equals("dir.v2/model.nfp"));
        check("windows separator", ModelBundle.preprocessorPath("x\\y.nfm").equals("x\\y.nfp"));
        check("another extension", ModelBundle.preprocessorPath("m.bin").equals("m.nfp"));
    }

    private static void testRoundTrip(){
        PreparedData data = prepared("label");
        Map<String, String> notes = new LinkedHashMap<>();
        notes.put("zeta", "last letter first");
        notes.put("alpha", "1");
        ModelBundle original = bundle(data, notes);

        Path dir = TestCsv.tempDir();
        String path = dir.resolve("churn.nfm").toString();
        original.save(path);
        check("model file exists", Files.exists(Paths.get(path)));
        check("text file exists", Files.exists(Paths.get(dir.resolve("churn.nfp").toString())));
        check("no temporary file is left", !Files.exists(Paths.get(dir.resolve("churn.nfp.tmp").toString())));

        ModelBundle loaded = ModelBundle.load(path);
        check("target", loaded.getTargetName().equals("label"));
        check("task", loaded.getTask() == TaskType.BINARY_CLASSIFICATION);
        check("classes", Arrays.equals(loaded.getClassNames(), original.getClassNames()) && loaded.getClassNames().length == 2);
        check("target is not numeric", !loaded.isNumericTarget());
        check("notes keep their order", loaded.getNotes().keySet().toString().equals("[zeta, alpha]") && loaded.getNotes().get("zeta").equals("last letter first"));
        check("feature names", Arrays.equals(loaded.getPreprocessor().getFeatureNames(), original.getPreprocessor().getFeatureNames()));

        var features = data.getTest().getFeatures();
        check("same network output", loaded.getNetwork().forward(features).approxEquals(original.getNetwork().forward(features), 0.0));

        original.save(path);
        check("save over existing files", ModelBundle.load(path).getClassNames().length == 2);
    }

    private static void testNotesWithOddText(){
        PreparedData data = prepared("label");
        Map<String, String> notes = new LinkedHashMap<>();
        notes.put("odd key\twith tab", "line one\nline two\\end");
        notes.put("empty", "");
        String path = TestCsv.tempDir().resolve("m.nfm").toString();
        bundle(data, notes).save(path);
        Map<String, String> back = ModelBundle.load(path).getNotes();
        check("odd text survives", back.get("odd key\twith tab").equals("line one\nline two\\end") && back.get("empty").isEmpty());
    }

    private static void testMissingFiles(){
        PreparedData data = prepared("label");
        Path dir = TestCsv.tempDir();

        String noModel = messageOf(() -> ModelBundle.load(dir.resolve("nothing.nfm").toString()));
        check("model not found, got " + noModel, noModel != null && noModel.contains("model file not found"));

        String path = dir.resolve("m.nfm").toString();
        bundle(data, new LinkedHashMap<String, String>()).save(path);
        try{
            Files.delete(Paths.get(dir.resolve("m.nfp").toString()));
        }catch(IOException e){
            throw new RuntimeException(e);
        }
        String noText = messageOf(() -> ModelBundle.load(path));
        check("preprocessor file missing, got " + noText, noText != null && noText.contains("m.nfp") && noText.contains("preprocessor") && noText.contains("Train the model again"));
    }

    private static void testDamagedFile(){
        PreparedData data = prepared("label");

        String path = freshModel(data);
        try{
            Path file = Paths.get(ModelBundle.preprocessorPath(path));
            String text = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
            Files.write(file, text.replace("label", "lab3l").getBytes(StandardCharsets.UTF_8));
        }catch(IOException e){
            throw new RuntimeException(e);
        }
        String changed = messageOf(() -> ModelBundle.load(path));
        check("a changed character, got " + changed, changed != null && changed.contains("checksum does not match"));

        String cut = freshModel(data);
        try{
            Path file = Paths.get(ModelBundle.preprocessorPath(cut));
            List<String> lines = new ArrayList<>(Files.readAllLines(file, StandardCharsets.UTF_8));
            Files.write(file, String.join("\n", lines.subList(0, lines.size() - 1)).getBytes(StandardCharsets.UTF_8));
        }catch(IOException e){
            throw new RuntimeException(e);
        }
        String noCrc = messageOf(() -> ModelBundle.load(cut));
        check("checksum line cut off, got " + noCrc, noCrc != null && noCrc.contains("no checksum"));

        String empty = freshModel(data);
        try{
            Files.write(Paths.get(ModelBundle.preprocessorPath(empty)), new byte[0]);
        }catch(IOException e){
            throw new RuntimeException(e);
        }
        String nothing = messageOf(() -> ModelBundle.load(empty));
        check("empty text file, got " + nothing, nothing != null && nothing.contains("is empty"));

        String binary = freshModel(data);
        try{
            Files.write(Paths.get(ModelBundle.preprocessorPath(binary)), new byte[]{(byte) 0xff, (byte) 0xfe, (byte) 0x80, (byte) 0x81});
        }catch(IOException e){
            throw new RuntimeException(e);
        }
        check("not text at all", messageOf(() -> ModelBundle.load(binary)) != null);
    }

    private static void testValidFileWithWrongContent(){
        PreparedData data = prepared("label");

        String version = freshModel(data);
        rewrite(version, lines -> {
            List<String> copy = new ArrayList<>(lines);
            copy.set(0, "NeuralForge bundle\t2");
            return copy;
        }, true);
        String v = messageOf(() -> ModelBundle.load(version));
        check("newer format version, got " + v, v != null && v.contains("format version 2") && v.contains("version 1"));

        String task = freshModel(data);
        rewrite(task, lines -> {
            List<String> copy = new ArrayList<>(lines);
            copy.set(3, "task\tTELEPATHY");
            return copy;
        }, true);
        String t = messageOf(() -> ModelBundle.load(task));
        check("unknown task, got " + t, t != null && t.contains("unknown task 'TELEPATHY'"));

        String extra = freshModel(data);
        rewrite(extra, lines -> {
            List<String> copy = new ArrayList<>(lines);
            copy.add("surprise\t1");
            return copy;
        }, true);
        String e = messageOf(() -> ModelBundle.load(extra));
        check("extra lines, got " + e, e != null && e.contains("unexpected extra lines"));

        String classes = freshModel(data);
        rewrite(classes, lines -> {
            List<String> copy = new ArrayList<>(lines);
            copy.set(4, "classes\t3");
            return copy;
        }, true);
        check("wrong class count gives an error", messageOf(() -> ModelBundle.load(classes)) != null);
    }

    private static void testMismatchedParts(){
        PreparedData data = prepared("label");
        String wrongInputs = messageOf(() -> ModelBundle.of(network(data.getTrain().featureCount() + 1, 2), data, new LinkedHashMap<String, String>()));
        check("wrong number of inputs, got " + wrongInputs, wrongInputs != null && wrongInputs.contains("do not belong together"));

        String wrongOutputs = messageOf(() -> ModelBundle.of(network(data.getTrain().featureCount(), 3), data, new LinkedHashMap<String, String>()));
        check("wrong number of outputs, got " + wrongOutputs, wrongOutputs != null && wrongOutputs.contains("3 outputs but there are 2 class names"));
    }

    private static void testLabelLookup(){
        PreparedData data = prepared("label");
        ModelBundle b = bundle(data, new LinkedHashMap<String, String>());
        int pos = Arrays.asList(b.getClassNames()).indexOf("pos");
        check("known class", b.classIndexOf("pos") == pos);
        check("case is ignored like in training", b.classIndexOf("POS") == pos && b.classIndexOf("  Pos ") == pos);
        check("unknown class", b.classIndexOf("maybe") == -1);
        check("missing labels", b.isMissingLabel("") && b.isMissingLabel("NA") && !b.isMissingLabel("pos"));

        StringBuilder sb = new StringBuilder("v,label\n");
        for(int i = 0; i < 20; i++){
            sb.append(i).append(",").append(i % 2 == 0 ? "1" : "2.0").append("\n");
        }
        PreparedData numeric = DataPipeline.loadByName(TestCsv.write(TestCsv.tempDir(), "n.csv", sb.toString()), "label", new DataOptions());
        ModelBundle nb = ModelBundle.of(network(numeric.getTrain().featureCount(), 2), numeric, new LinkedHashMap<String, String>());
        check("numeric target flag", nb.isNumericTarget());
        check("1.0 is class 1", nb.classIndexOf("1.0") == 0 && nb.classIndexOf("1") == 0);
        check("2 is class 2", nb.classIndexOf("2") == 1 && nb.classIndexOf("2.00") == 1);
        check("numeric flag survives saving", ModelBundle.load(saved(nb)).isNumericTarget());
    }

    private static String saved(ModelBundle b){
        String path = TestCsv.tempDir().resolve("n.nfm").toString();
        b.save(path);
        return path;
    }
}

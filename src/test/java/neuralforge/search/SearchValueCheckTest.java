package neuralforge.search;

import neuralforge.TestCsv;
import neuralforge.cli.ConfigException;
import java.nio.file.Path;
import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class SearchValueCheckTest{

    public static void main(String[] args){
        testGoodSpaces();
        testBadGridValue();
        testOutOfRange();
        testRandomEnds();
        testIntegerRange();
        testOtherSettings();
        testProbeValues();
        finish();
    }

    private static SearchConfig config(String space){
        Path dir = TestCsv.tempDir();
        String data = TestCsv.write(dir, "d.csv", TestCsv.learnable(80, 3));
        String text = "[data]\nfile = " + data + "\ntarget = label\n[search]\nmode = grid\n[space]\n" + space;
        return SearchConfig.fromFile(TestCsv.write(dir, "s.cfg", text), Arrays.asList());
    }

    private static String message(String space, String mode){
        Path dir = TestCsv.tempDir();
        String data = TestCsv.write(dir, "d.csv", TestCsv.learnable(80, 3));
        String text = "[data]\nfile = " + data + "\ntarget = label\n[search]\nmode = " + mode + "\n[space]\n" + space;
        try{
            SearchConfig.fromFile(TestCsv.write(dir, "s.cfg", text), Arrays.asList());
        }catch(ConfigException e){
            return e.getMessage();
        }
        return null;
    }

    private static void testGoodSpaces(){
        check("a normal grid is accepted", config("train.learning_rate = grid 0.001 | 0.01 | 0.1\nmodel.dropout = grid 0 | 0.2\n") != null);
        check("hidden layer sizes are accepted", config("model.hidden = grid 8 | 16,16\n") != null);
    }

    private static void testBadGridValue(){
        String m = message("train.learning_rate = grid abc | 0.1\n", "grid");
        check("a word instead of a number is refused", m != null && m.contains("train.learning_rate") && m.contains("abc"));
        check("the message names the line of the [space] entry", m != null && m.contains("line 7"));

        String choice = message("train.optimizer = grid adam | nonsense\n", "grid");
        check("a wrong choice is refused", choice != null && choice.contains("nonsense"));
    }

    private static void testOutOfRange(){
        String m = message("train.learning_rate = grid 0.01 | 5000\n", "grid");
        check("a learning rate of 5000 is refused", m != null && m.contains("5000"));

        String dropout = message("model.dropout = grid 0.1 | 1.5\n", "grid");
        check("a dropout above 1 is refused", dropout != null && dropout.contains("1.5"));
    }

    private static void testRandomEnds(){
        check("a good log range", message("train.learning_rate = log 0.0001 0.1\n", "random") == null);
        String high = message("train.learning_rate = log 0.0001 5000\n", "random");
        check("a range that ends outside the allowed values is refused", high != null && high.contains("5000"));
        String low = message("train.learning_rate = log 0 0.1\n", "random");
        check("a range that starts outside is refused", low != null);
    }

    private static void testIntegerRange(){
        check("a good integer range", message("train.batch_size = int 8 128\n", "random") == null);
        String bad = message("train.batch_size = int 0 128\n", "random");
        check("an integer range that starts at 0 is refused", bad != null && bad.contains("train.batch_size"));
    }

    private static void testOtherSettings(){
        String unknown = message("train.foo = grid 1 | 2\n", "grid");
        check("an unknown setting is still refused", unknown != null);
        check("hidden none and a size can be mixed", message("model.hidden = grid none | 8\n", "grid") == null);
    }

    private static void testProbeValues(){
        check("a grid probes all its values", ParamSpec.parse("grid 1 | 2 | 3").probeValues().equals(Arrays.asList("1", "2", "3")));
        check("a range probes all its steps", ParamSpec.parse("range 1 3 1").probeValues().size() == 3);
        check("a log range probes its two ends", ParamSpec.parse("log 0.001 0.1").probeValues().equals(Arrays.asList("0.001", "0.1")));
        check("an integer range probes its two ends", ParamSpec.parse("int 8 128").probeValues().equals(Arrays.asList("8", "128")));
        check("a uniform range probes its two ends", ParamSpec.parse("uniform 0 0.5").probeValues().equals(Arrays.asList("0", "0.5")));
    }
}

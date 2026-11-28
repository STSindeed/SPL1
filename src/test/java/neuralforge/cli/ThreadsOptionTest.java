package neuralforge.cli;

import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class ThreadsOptionTest{

    public static void main(String[] args){
        testNotGiven();
        testForms();
        testPlaces();
        testErrors();
        finish();
    }

    private static String messageOf(String... args){
        try{
            ThreadsOption.extract(args);
        }catch(UsageException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName();
        }
        return null;
    }

    private static void testNotGiven(){
        ThreadsOption.Result r = ThreadsOption.extract(new String[]{"train", "run.cfg", "--set", "train.epochs=5"});
        check("nothing is removed", Arrays.equals(r.getArgs(), new String[]{"train", "run.cfg", "--set", "train.epochs=5"}));
        check("no value", r.getThreads() == null);
        check("no arguments at all", ThreadsOption.extract(new String[0]).getArgs().length == 0 && ThreadsOption.extract(new String[0]).getThreads() == null);
    }

    private static void testForms(){
        check("with a space", ThreadsOption.extract(new String[]{"--threads", "4"}).getThreads() == 4);
        check("with =", ThreadsOption.extract(new String[]{"--threads=8"}).getThreads() == 8);
        check("0 is allowed (all processors)", ThreadsOption.extract(new String[]{"--threads", "0"}).getThreads() == 0);
        check("spaces around the number", ThreadsOption.extract(new String[]{"--threads= 3 "}).getThreads() == 3);
        check("the biggest allowed", ThreadsOption.extract(new String[]{"--threads", "1024"}).getThreads() == 1024);
    }

    private static void testPlaces(){
        ThreadsOption.Result first = ThreadsOption.extract(new String[]{"--threads", "2", "train", "run.cfg"});
        check("at the start", Arrays.equals(first.getArgs(), new String[]{"train", "run.cfg"}) && first.getThreads() == 2);

        ThreadsOption.Result middle = ThreadsOption.extract(new String[]{"predict", "--threads=3", "m.nfm", "d.csv"});
        check("in the middle", Arrays.equals(middle.getArgs(), new String[]{"predict", "m.nfm", "d.csv"}) && middle.getThreads() == 3);

        ThreadsOption.Result last = ThreadsOption.extract(new String[]{"mnist-tuned", "10", "--threads", "0"});
        check("at the end", Arrays.equals(last.getArgs(), new String[]{"mnist-tuned", "10"}) && last.getThreads() == 0);

        check("the returned arguments are a copy", last.getArgs() != last.getArgs());
        check("other options that start with --t are left alone", Arrays.equals(ThreadsOption.extract(new String[]{"--top", "3"}).getArgs(), new String[]{"--top", "3"}));
    }

    private static void testErrors(){
        String missing = messageOf("train", "--threads");
        check("value missing, got " + missing, missing != null && missing.contains("--threads needs a number"));

        String word = messageOf("--threads", "many");
        check("not a number, got " + word, word != null && word.contains("whole number") && word.contains("'many'"));

        String decimal = messageOf("--threads=2.5");
        check("a decimal number", decimal != null && decimal.contains("whole number"));

        String negative = messageOf("--threads", "-1");
        check("negative, got " + negative, negative != null && negative.contains("between 0 and 1024"));

        String huge = messageOf("--threads=5000");
        check("too big", huge != null && huge.contains("between 0 and 1024"));

        String twice = messageOf("--threads", "2", "--threads=3");
        check("given twice, got " + twice, twice != null && twice.contains("more than once"));

        String empty = messageOf("--threads=");
        check("empty value", empty != null && empty.contains("whole number"));
    }
}

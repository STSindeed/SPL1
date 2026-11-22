package neuralforge.cli;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import static neuralforge.TestHelper.*;

public class SuggestionsTest{

    public static void main(String[] args){
        testDistance();
        testDistanceIsSymmetric();
        testClosest();
        testHint();
        finish();
    }

    private static void testDistance(){
        check("equal words", Suggestions.distance("abc", "abc") == 0);
        check("both empty", Suggestions.distance("", "") == 0);
        check("to empty is the length", Suggestions.distance("abc", "") == 3);
        check("from empty is the length", Suggestions.distance("", "abcd") == 4);
        check("one insertion", Suggestions.distance("epoch", "epochs") == 1);
        check("one deletion", Suggestions.distance("epochs", "epoch") == 1);
        check("one replacement", Suggestions.distance("cat", "cut") == 1);
        check("two letters swapped count 2", Suggestions.distance("trian", "train") == 2);
        check("kitten to sitting", Suggestions.distance("kitten", "sitting") == 3);
        check("flaw to lawn", Suggestions.distance("flaw", "lawn") == 2);
        check("nothing in common", Suggestions.distance("abc", "xyz") == 3);
    }

    private static void testDistanceIsSymmetric(){
        String[] words = {"", "a", "train", "predict", "learning_rate", "learn_rate", "optimizer", "optimiser"};
        boolean symmetric = true;
        for(String a : words){
            for(String b : words){
                symmetric &= Suggestions.distance(a, b) == Suggestions.distance(b, a);
            }
        }
        check("distance(a, b) = distance(b, a)", symmetric);
    }

    private static void testClosest(){
        List<String> commands = Arrays.asList("train", "predict", "evaluate", "inspect", "template", "help");
        check("typo of train", "train".equals(Suggestions.closest("trian", commands)));
        check("typo of predict", "predict".equals(Suggestions.closest("predcit", commands)));
        check("typo of evaluate", "evaluate".equals(Suggestions.closest("evalute", commands)));
        check("case is ignored", "train".equals(Suggestions.closest("TRAIN", commands)));
        check("far words get no suggestion", Suggestions.closest("banana", commands) == null);
        check("empty candidates", Suggestions.closest("train", new ArrayList<String>()) == null);

        List<String> keys = Arrays.asList("train.epochs", "train.batch_size", "train.optimizer", "model.hidden");
        check("long key with one letter missing", "train.epochs".equals(Suggestions.closest("train.epoch", keys)));
        check("long key with a wrong letter", "train.optimizer".equals(Suggestions.closest("train.optimiser", keys)));

        check("tie goes to the first", "cat".equals(Suggestions.closest("cbt", Arrays.asList("cat", "cut"))));
    }

    private static void testHint(){
        List<String> commands = Arrays.asList("train", "predict");
        check("hint text", " (did you mean 'train'?)".equals(Suggestions.hint("trian", commands)));
        check("no hint when nothing is close", Suggestions.hint("zzzzzz", commands).isEmpty());
    }
}

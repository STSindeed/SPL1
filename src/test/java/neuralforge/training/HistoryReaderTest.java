package neuralforge.training;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import static neuralforge.TestHelper.*;

public class HistoryReaderTest{

    public static void main(String[] args) throws IOException{
        testRoundTrip();
        testNaNCells();
        testOtherColumnOrder();
        testErrors();
        finish();
    }

    private static Path write(String text) throws IOException{
        Path file = Files.createTempFile("history", ".csv");
        Files.write(file, text.getBytes(StandardCharsets.UTF_8));
        file.toFile().deleteOnExit();
        return file;
    }

    private static void testRoundTrip() throws IOException{
        TrainingHistory original = new TrainingHistory(4);
        original.record(0.9, 0.70, 0.8, 0.72, 1.5, 0.1);
        original.record(0.5, 0.85, 0.6, 0.83, 1.4, 0.05);
        original.record(0.3, 0.91, 0.45, 0.88, 1.6, 0.025);

        Path file = Files.createTempFile("history", ".csv");
        file.toFile().deleteOnExit();
        original.saveCsv(file.toString());

        TrainingHistory copy = HistoryReader.read(file.toString());
        check("same number of epochs", copy.epochCount() == 3);

        boolean same = true;
        for(int i = 0; i < 3; i++){
            same &= near(copy.getTrainLoss(i), original.getTrainLoss(i), 1e-6);
            same &= near(copy.getTrainAccuracy(i), original.getTrainAccuracy(i), 1e-6);
            same &= near(copy.getValidationLoss(i), original.getValidationLoss(i), 1e-6);
            same &= near(copy.getValidationAccuracy(i), original.getValidationAccuracy(i), 1e-6);
            same &= near(copy.getSeconds(i), original.getSeconds(i), 1e-3);
            same &= near(copy.getLearningRate(i), original.getLearningRate(i), 1e-8);
        }
        check("all numbers are the same", same);
        check("best epoch is found again", copy.bestValidationEpoch() == 2);
    }

    private static void testNaNCells() throws IOException{
        TrainingHistory original = new TrainingHistory(2);
        original.record(0.9, 0.70, Double.NaN, Double.NaN, 1.5);
        original.record(0.5, 0.85, Double.NaN, Double.NaN, 1.4);

        Path file = Files.createTempFile("history", ".csv");
        file.toFile().deleteOnExit();
        original.saveCsv(file.toString());

        TrainingHistory copy = HistoryReader.read(file.toString());
        check("empty validation cell is NaN", Double.isNaN(copy.getValidationLoss(0)) && Double.isNaN(copy.getValidationAccuracy(1)));
        check("empty learning rate cell is NaN", Double.isNaN(copy.getLearningRate(0)));
        check("no best epoch without validation", copy.bestValidationEpoch() == -1);
        check("training numbers are there", near(copy.getTrainLoss(1), 0.5, 1e-6));
    }

    private static void testOtherColumnOrder() throws IOException{
        Path file = write("seconds, Train_Accuracy ,note,TRAIN_LOSS,validation_accuracy\n"
            + "2.0,0.80,a,0.7,0.78\n"
            + "2.5,0.90,b,0.4,nan\n"
            + "2.1,0.95,c,Infinity,\n");

        TrainingHistory history = HistoryReader.read(file.toString());
        check("three epochs", history.epochCount() == 3);
        check("columns are found by name", near(history.getTrainLoss(0), 0.7, 1e-12) && near(history.getTrainAccuracy(1), 0.90, 1e-12));
        check("optional column that is there", near(history.getValidationAccuracy(0), 0.78, 1e-12) && near(history.getSeconds(2), 2.1, 1e-12));
        check("nan and empty cells are NaN", Double.isNaN(history.getValidationAccuracy(1)) && Double.isNaN(history.getValidationAccuracy(2)));
        check("optional column that is missing", Double.isNaN(history.getValidationLoss(0)) && Double.isNaN(history.getLearningRate(0)));
        check("infinite values become NaN", Double.isNaN(history.getTrainLoss(2)));
    }

    private static String message(Runnable code){
        try{
            code.run();
        }catch(RuntimeException e){
            return e.getMessage();
        }
        return null;
    }

    private static void testErrors() throws IOException{
        String missing = message(() -> HistoryReader.read("no/such/folder/history.csv"));
        check("missing file says so", missing != null && missing.contains("not found"));

        Path empty = write("");
        String emptyMessage = message(() -> HistoryReader.read(empty.toString()));
        check("empty file says so", emptyMessage != null && emptyMessage.contains("empty"));

        Path headerOnly = write("epoch,train_loss,train_accuracy\n");
        String noRows = message(() -> HistoryReader.read(headerOnly.toString()));
        check("header without epochs says so", noRows != null && noRows.contains("no epochs"));

        Path other = write("sepal_length,sepal_width,species\n5.1,3.5,setosa\n");
        String wrongFile = message(() -> HistoryReader.read(other.toString()));
        check("a file that is no history is named as such", wrongFile != null && wrongFile.contains("train_loss") && wrongFile.contains("does not look like"));

        Path noAccuracy = write("epoch,train_loss\n1,0.5\n");
        String noAccuracyMessage = message(() -> HistoryReader.read(noAccuracy.toString()));
        check("missing train_accuracy is named", noAccuracyMessage != null && noAccuracyMessage.contains("train_accuracy"));

        Path badNumber = write("epoch,train_loss,train_accuracy\n1,0.5,0.8\n2,abc,0.9\n");
        String badMessage = message(() -> HistoryReader.read(badNumber.toString()));
        check("a bad number is reported with line and column", badMessage != null && badMessage.contains("line 3")
            && badMessage.contains("train_loss") && badMessage.contains("abc"));

        Path shortRow = write("epoch,train_loss,train_accuracy\n1,0.5,0.8\n2,0.4\n");
        String shortMessage = message(() -> HistoryReader.read(shortRow.toString()));
        check("a short row is reported", shortMessage != null && shortMessage.contains("line 3"));
    }
}

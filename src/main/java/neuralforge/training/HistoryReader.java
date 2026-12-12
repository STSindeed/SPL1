package neuralforge.training;

import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import neuralforge.data.DataFormatException;

public class HistoryReader{

    private HistoryReader(){
    }

    public static TrainingHistory read(String path){
        CsvTable table = CsvReader.read(path, true);

        int rows = table.rowCount();
        if(rows == 0){
            throw new DataFormatException(path + " has a header but no epochs, nothing to show");
        }

        int trainLoss = requiredColumn(table, "train_loss", path);
        int trainAccuracy = requiredColumn(table, "train_accuracy", path);

        int validationLoss = findColumn(table, "validation_loss");
        int validationAccuracy = findColumn(table, "validation_accuracy");
        int seconds = findColumn(table, "seconds");
        int learningRate = findColumn(table, "learning_rate");

        TrainingHistory history = new TrainingHistory(rows);
        for(int r = 0; r < rows; r++){
            history.record(
                number(table, r, trainLoss),
                number(table, r, trainAccuracy),
                number(table, r, validationLoss),
                number(table, r, validationAccuracy),
                number(table, r, seconds),
                number(table, r, learningRate));
        }
        return history;
    }

    private static int findColumn(CsvTable table, String name){
        String[] header = table.getHeader();
        for(int i = 0; i < header.length; i++){
            if(header[i].trim().equalsIgnoreCase(name)){
                return i;
            }
        }
        return -1;
    }

    private static int requiredColumn(CsvTable table, String name, String path){
        int index = findColumn(table, name);
        if(index == -1){
            throw new DataFormatException(path + " does not look like a training history: there is no column '" + name
                + "'. A history file starts with the line epoch,learning_rate,train_loss,train_accuracy,validation_loss,validation_accuracy,seconds");
        }
        return index;
    }

    private static double number(CsvTable table, int row, int column){
        if(column == -1){
            return Double.NaN;
        }
        String text = table.get(row, column).trim();
        if(text.isEmpty() || text.equalsIgnoreCase("nan")){
            return Double.NaN;
        }
        double value;
        try{
            value = Double.parseDouble(text);
        }catch(NumberFormatException e){
            throw DataFormatException.at(table.lineNumber(row), table.getHeader()[column], "'" + text + "' is not a number");
        }
        if(Double.isInfinite(value)){
            return Double.NaN;
        }
        return value;
    }
}

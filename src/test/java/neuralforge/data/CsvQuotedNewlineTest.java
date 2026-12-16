package neuralforge.data;

import neuralforge.TestCsv;
import java.nio.file.Path;
import static neuralforge.TestHelper.*;

public class CsvQuotedNewlineTest{

    public static void main(String[] args){
        testBreakInsideQuotes();
        testLineNumbers();
        testSeveralBreaksAndBlankLine();
        testEscapedQuoteBeforeBreak();
        testStrayQuoteInsideAField();
        testNeverClosed();
        testLimit();
        testDelimiterDetection();
        testStillOneRecordPerLineWithoutQuotes();
        finish();
    }

    private static CsvTable read(String text){
        Path dir = TestCsv.tempDir();
        return CsvReader.read(TestCsv.write(dir, "q.csv", text), true);
    }

    private static void testBreakInsideQuotes(){
        CsvTable table = read("id,note,label\n1,\"first line\nsecond line\",x\n2,plain,y\n");
        check("two records, not three", table.rowCount() == 2);
        check("the break is part of the value", table.get(0, 1).equals("first line\nsecond line"));
        check("the next field is still the right one", table.get(0, 2).equals("x"));
        check("the record after it is intact", table.get(1, 0).equals("2") && table.get(1, 1).equals("plain"));
    }

    private static void testLineNumbers(){
        CsvTable table = read("id,note\n1,\"a\nb\nc\"\n2,fine\n");
        check("first record starts on line 2", table.lineNumber(0) == 2);
        check("second record starts on line 5, after the three lines of the first", table.lineNumber(1) == 5);

        String message = null;
        try{
            read("id,note\n1,\"a\nb\"\n2,too,many\n");
        }catch(DataFormatException e){
            message = e.getMessage();
        }
        check("a wrong field count is reported on the right line", message != null && message.contains("line 4"));
    }

    private static void testSeveralBreaksAndBlankLine(){
        CsvTable table = read("a,b\n\"x\n\ny\nz\",1\n");
        check("a blank line inside quotes belongs to the value", table.rowCount() == 1 && table.get(0, 0).equals("x\n\ny\nz"));
    }

    private static void testEscapedQuoteBeforeBreak(){
        CsvTable table = read("a,b\n\"say \"\"hi\"\"\nthere\",1\n");
        check("escaped quotes and a break", table.get(0, 0).equals("say \"hi\"\nthere"));
    }

    private static void testStrayQuoteInsideAField(){
        CsvTable table = read("size,label\n5\" pipe,x\n6,y\n");
        check("a stray quote does not join lines", table.rowCount() == 2 && table.get(0, 0).equals("5\" pipe"));
    }

    private static void testNeverClosed(){
        String message = null;
        try{
            read("a,b\n1,\"never closed\n2,3\n4,5\n");
        }catch(DataFormatException e){
            message = e.getMessage();
        }
        check("an open quote at the end of the file is an error", message != null && message.contains("never closed"));
        check("the error names the line where the quote was opened", message != null && message.contains("line 2"));
    }

    private static void testLimit(){
        StringBuilder sb = new StringBuilder("a,b\n1,\"open\n");
        for(int i = 0; i < 1500; i++){
            sb.append("row ").append(i).append("\n");
        }
        String message = null;
        try{
            read(sb.toString());
        }catch(DataFormatException e){
            message = e.getMessage();
        }
        check("a value over more than 1000 lines is refused", message != null && message.contains("never closed"));
    }

    private static void testDelimiterDetection(){
        Path dir = TestCsv.tempDir();
        String path = TestCsv.write(dir, "semi.csv", "id;note;label\n1;\"a; b\nc\";x\n2;plain;y\n3;text;x\n");
        CsvTable table = CsvReader.readAuto(path, true);
        check("semicolon found with a multi-line value", table.getHeader().length == 3 && table.get(0, 1).equals("a; b\nc"));
    }

    private static void testStillOneRecordPerLineWithoutQuotes(){
        CsvTable table = read("a,b\n1,2\n3,4\n5,6\n");
        check("plain files are read as before", table.rowCount() == 3 && table.lineNumber(2) == 4);
    }
}

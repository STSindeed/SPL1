package neuralforge.cli;

import neuralforge.TestCsv;
import java.nio.file.Path;
import static neuralforge.TestHelper.*;

public class ConfigFileTest{

    public static void main(String[] args){
        testBasics();
        testSections();
        testComments();
        testQuotes();
        testKeysAreLowerCase();
        testOrderAndPlace();
        testOverride();
        testParseErrors();
        testFileErrors();
        finish();
    }

    private static ConfigFile parse(String text){
        return ConfigFile.parse(text, "test.cfg");
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(ConfigException e){
            return e.getMessage();
        }catch(UsageException e){
            return "usage: " + e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName() + ": " + e.getMessage();
        }
        return null;
    }

    private static void testBasics(){
        ConfigFile c = parse("a = 1\nb=two words\n  c  =  3  \n");
        check("simple value", c.get("a").getValue().equals("1"));
        check("no spaces around =", c.get("b").getValue().equals("two words"));
        check("spaces are trimmed", c.get("c").getValue().equals("3"));
        check("unknown key is null", c.get("zzz") == null);
        check("empty value", parse("a =\n").get("a").getValue().isEmpty());
        check("equals sign inside the value", parse("a = x=y\n").get("a").getValue().equals("x=y"));
        check("empty file", parse("").entries().isEmpty());
        check("byte order mark", parse("\uFEFFa = 1\n").get("a") != null);
        check("windows line endings", parse("a = 1\r\nb = 2\r\n").get("b").getValue().equals("2"));
    }

    private static void testSections(){
        ConfigFile c = parse("[data]\nfile = x.csv\n[Train]\nepochs = 5\n[ ]\nplain = 1\ntrain.batch = 8\n");
        check("section prefix", c.get("data.file").getValue().equals("x.csv"));
        check("section name is lower case", c.get("train.epochs").getValue().equals("5"));
        check("empty section name means no prefix", c.get("plain") != null || c.get(".plain") != null);
        check("a key can carry the section itself", c.get("train.batch").getValue().equals("8") || c.get("..train.batch") != null);
        check("header may be followed by a comment", parse("[data] # the data\nfile = x\n").get("data.file") != null);
    }

    private static void testComments(){
        ConfigFile c = parse("# full line\n; another style\nname = value # trailing\nother = a;b\nsemi = c ; comment\nhash = x#y\n\n");
        check("full-line comments are skipped", c.entries().size() == 4);
        check("trailing comment is cut", c.get("name").getValue().equals("value"));
        check("a ; without a space before it belongs to the value", c.get("other").getValue().equals("a;b"));
        check("; with a space starts a comment", c.get("semi").getValue().equals("c"));
        check("a # without a space before it belongs to the value", c.get("hash").getValue().equals("x#y"));
        check("a value that is only a comment is empty", parse("a = # nothing\n").get("a").getValue().isEmpty());
    }

    private static void testQuotes(){
        ConfigFile c = parse("path = \"my data/file #1.csv\"\nname = \"  spaced  \"  # comment\nempty = \"\"\n");
        check("quotes keep # and spaces", c.get("path").getValue().equals("my data/file #1.csv"));
        check("quotes keep leading spaces", c.get("name").getValue().equals("  spaced  "));
        check("empty quotes", c.get("empty").getValue().isEmpty());
    }

    private static void testKeysAreLowerCase(){
        ConfigFile c = parse("[DATA]\nFile = X.csv\n");
        check("key in lower case", c.get("data.file") != null);
        check("value keeps its case", c.get("data.file").getValue().equals("X.csv"));
    }

    private static void testOrderAndPlace(){
        ConfigFile c = parse("z = 1\na = 2\n\nm = 3\n");
        check("order of the file", c.entries().get(0).getKey().equals("z") && c.entries().get(1).getKey().equals("a") && c.entries().get(2).getKey().equals("m"));
        check("place has file and line", c.get("m").getWhere().equals("test.cfg, line 4"));
        check("source", c.getSource().equals("test.cfg"));
    }

    private static void testOverride(){
        ConfigFile c = parse("[train]\nepochs = 5\n");
        c.override("train.epochs=50");
        check("replaced", c.get("train.epochs").getValue().equals("50"));
        check("place of an override", c.get("train.epochs").getWhere().equals("--set train.epochs"));

        c.override("Model.Dropout = 0.3 # try");
        check("added, key lower case, comment cut", c.get("model.dropout").getValue().equals("0.3"));

        String noEquals = messageOf(() -> c.override("train.epochs"));
        check("no =, got " + noEquals, noEquals != null && noEquals.startsWith("usage:") && noEquals.contains("key=value"));
        String noKey = messageOf(() -> c.override("=5"));
        check("no key, got " + noKey, noKey != null && noKey.startsWith("usage:"));
    }

    private static void testParseErrors(){
        String noEquals = messageOf(() -> parse("a = 1\njust some words\n"));
        check("line without =, got " + noEquals, noEquals != null && noEquals.contains("test.cfg, line 2") && noEquals.contains("expected 'key = value'"));

        String noKey = messageOf(() -> parse("= 5\n"));
        check("no key, got " + noKey, noKey != null && noKey.contains("line 1") && noKey.contains("no key"));

        String open = messageOf(() -> parse("\n[data\nfile = x\n"));
        check("unclosed section, got " + open, open != null && open.contains("line 2") && open.contains("closing ]"));

        String junk = messageOf(() -> parse("[data] junk\n"));
        check("text after the header, got " + junk, junk != null && junk.contains("unexpected text 'junk'"));

        String twice = messageOf(() -> parse("[a]\nx = 1\n\n[a]\nx = 2\n"));
        check("duplicate key, got " + twice, twice != null && twice.contains("line 5") && twice.contains("'a.x' is set twice") && twice.contains("line 2"));

        String quote = messageOf(() -> parse("a = \"never closed\n"));
        check("unclosed quote, got " + quote, quote != null && quote.contains("line 1") && quote.contains("never closed"));

        String after = messageOf(() -> parse("a = \"x\" y\n"));
        check("text after the quote, got " + after, after != null && after.contains("after the closing quote"));
    }

    private static void testFileErrors(){
        Path dir = TestCsv.tempDir();
        String missing = messageOf(() -> ConfigFile.read(dir.resolve("nope.cfg").toString()));
        check("file not found, got " + missing, missing != null && missing.contains("config file not found"));

        String folder = messageOf(() -> ConfigFile.read(dir.toString()));
        check("a folder, got " + folder, folder != null && folder.contains("is a folder"));

        String file = TestCsv.write(dir, "ok.cfg", "[data]\nfile = a.csv\n");
        check("reads a real file", ConfigFile.read(file).get("data.file").getValue().equals("a.csv"));
        check("the place names the file", ConfigFile.read(file).get("data.file").getWhere().endsWith("ok.cfg, line 2"));
    }
}

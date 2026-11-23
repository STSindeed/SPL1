package neuralforge.cli;

import static neuralforge.TestHelper.*;

public class ConfigFileExtrasTest{

    public static void main(String[] args){
        testCopy();
        testWithout();
        testPrefix();
        testSet();
        testToText();
        testRoundTrip();
        testQuoting();
        testTemplateRoundTrip();
        finish();
    }

    private static ConfigFile parse(String text){
        return ConfigFile.parse(text, "t.cfg");
    }

    private static ConfigFile build(String... keyAndValue){
        ConfigFile file = ConfigFile.parse("", "t.cfg");
        for(int i = 0; i < keyAndValue.length; i += 2){
            file.set(keyAndValue[i], keyAndValue[i + 1], "test");
        }
        return file;
    }

    private static void testCopy(){
        ConfigFile original = parse("[a]\nx = 1\n");
        ConfigFile copy = original.copy();
        copy.override("a.x=2");
        copy.override("b.y=3");
        check("the copy changed", copy.get("a.x").getValue().equals("2") && copy.get("b.y") != null);
        check("the original did not", original.get("a.x").getValue().equals("1") && original.get("b.y") == null);
        check("the copy keeps the source", copy.getSource().equals("t.cfg"));
    }

    private static void testWithout(){
        ConfigFile file = parse("[data]\nfile = x\n[search]\nmode = grid\nfolds = 3\n[space]\ntrain.lr = grid 1\n[train]\nepochs = 5\n");
        ConfigFile run = file.without("search.", "space.");
        check("only the run settings are left", run.entries().size() == 2 && run.get("data.file") != null && run.get("train.epochs") != null);
        check("the order is kept", run.entries().get(0).getKey().equals("data.file"));
        check("the original is not changed", file.entries().size() == 5);
        check("nothing removed when no prefix matches", file.without("zzz.").entries().size() == 5);
        check("a prefix is a prefix, not a part of the name", parse("researchx = 1\n").without("search.").entries().size() == 1);
    }

    private static void testPrefix(){
        ConfigFile file = parse("[search]\nmode = grid\nfolds = 3\n[data]\nfile = x\n");
        check("entries of a prefix", file.entriesWithPrefix("search.").size() == 2 && file.entriesWithPrefix("search.").get(1).getKey().equals("search.folds"));
        check("none found", file.entriesWithPrefix("model.").isEmpty());
    }

    private static void testSet(){
        ConfigFile file = parse("[a]\nx = 1\n");
        file.set("a.x", "has # hash", "somewhere");
        check("the value is taken as it is", file.get("a.x").getValue().equals("has # hash"));
        check("the place is the one given", file.get("a.x").getWhere().equals("somewhere"));
        file.set("new.key", "v", "here");
        check("a new setting", file.get("new.key").getValue().equals("v"));
    }

    private static void testToText(){
        ConfigFile file = parse("[data]\nfile = x.csv\ntarget = y\n[train]\nepochs = 5\n");
        String text = file.toText();
        check("sections and settings, got\n" + text, text.equals("[data]\nfile = x.csv\ntarget = y\n\n[train]\nepochs = 5\n"));
    }

    private static void testRoundTrip(){
        ConfigFile file = parse("[data]\nfile = my data/x.csv\n[model]\nhidden = 32, 16\n[train]\nepochs = 5\noptimizer = adam\n[output]\nmodel = m.nfm\nhistory =\n");
        ConfigFile back = parse(file.toText());
        boolean same = back.entries().size() == file.entries().size();
        for(ConfigFile.Entry e : file.entries()){
            same &= back.get(e.getKey()) != null && back.get(e.getKey()).getValue().equals(e.getValue());
        }
        check("the same settings after writing and reading", same);
        check("an empty value survives", back.get("output.history").getValue().isEmpty());
        check("a value with a comma survives", back.get("model.hidden").getValue().equals("32, 16"));
    }

    private static void testQuoting(){
        ConfigFile file = build("a.plain", "text", "a.spaces", "  padded  ", "a.hash", "x # y", "a.semi", "x ; y", "a.start", "#tag", "a.tab", "a\tb");
        String text = file.toText();
        ConfigFile back = parse(text);
        check("plain text is not quoted", text.contains("plain = text\n"));
        check("spaces at the ends survive", back.get("a.spaces").getValue().equals("  padded  "));
        check("a hash sign with a space survives", back.get("a.hash").getValue().equals("x # y"));
        check("a semicolon with a space survives", back.get("a.semi").getValue().equals("x ; y"));
        check("a value that starts with # survives", back.get("a.start").getValue().equals("#tag"));
        check("a tab survives", back.get("a.tab").getValue().equals("a\tb"));

        ConfigFile withQuote = build("a.q", "say \"hi\" # now");
        expectThrows("a value with a quote that needs quoting cannot be written", () -> withQuote.toText());
        check("a quote in a harmless value is fine", parse(build("a.q", "say \"hi\"").toText()).get("a.q").getValue().equals("say \"hi\""));
    }

    private static void testTemplateRoundTrip(){
        ConfigFile template = ConfigFile.parse(RunConfig.template(), "template");
        ConfigFile back = parse(template.toText());
        check("same number of settings", back.entries().size() == template.entries().size());
        RunConfig a = RunConfig.fromConfigFile(template);
        RunConfig b = RunConfig.fromConfigFile(back);
        check("the same run", a.getEpochs() == b.getEpochs() && a.getHidden().equals(b.getHidden()) && a.getModelPath().equals(b.getModelPath())
            && a.getOptimizer().equals(b.getOptimizer()) && a.getTestFraction() == b.getTestFraction());
        check("the template has many settings", back.entries().size() > 20);
    }
}

package neuralforge.gui;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import static neuralforge.TestHelper.*;

public class HistoryFinderTest{

    public static void main(String[] args) throws IOException{
        testClosestToTheModel();
        testNoModel();
        testNothingThere();
        finish();
    }

    private static File file(Path folder, String name, long lastModified) throws IOException{
        Path path = folder.resolve(name);
        Files.write(path, new byte[]{1, 2, 3});
        File file = path.toFile();
        file.setLastModified(lastModified);
        file.deleteOnExit();
        return file;
    }

    private static void testClosestToTheModel() throws IOException{
        Path folder = Files.createTempDirectory("finder");
        folder.toFile().deleteOnExit();

        long now = 1_700_000_000_000L;
        File model = file(folder, "mnist.nfm", now);
        File tuned = file(folder, "tuned.csv", now + 2_000);
        File plain = file(folder, "plain.csv", now - 3_600_000);
        String[] candidates = {plain.getPath(), tuned.getPath()};

        check("the history written with the model wins", tuned.getPath().equals(HistoryFinder.find(model.getPath(), candidates)));

        model.setLastModified(now - 3_600_500);
        check("the other one wins when the model is from its run", plain.getPath().equals(HistoryFinder.find(model.getPath(), candidates)));

        String[] reversed = {tuned.getPath(), plain.getPath()};
        check("order does not matter", plain.getPath().equals(HistoryFinder.find(model.getPath(), reversed)));

        String[] withMissing = {folder.resolve("gone.csv").toString(), tuned.getPath()};
        check("missing candidates are skipped", tuned.getPath().equals(HistoryFinder.find(model.getPath(), withMissing)));
    }

    private static void testNoModel() throws IOException{
        Path folder = Files.createTempDirectory("finder");
        folder.toFile().deleteOnExit();

        long now = 1_700_000_000_000L;
        File older = file(folder, "older.csv", now - 5_000);
        File newer = file(folder, "newer.csv", now);
        String[] candidates = {older.getPath(), newer.getPath()};

        check("without a model the newest wins", newer.getPath().equals(HistoryFinder.find(folder.resolve("none.nfm").toString(), candidates)));
    }

    private static void testNothingThere() throws IOException{
        Path folder = Files.createTempDirectory("finder");
        folder.toFile().deleteOnExit();
        String[] candidates = {folder.resolve("a.csv").toString(), folder.resolve("b.csv").toString()};
        check("no files give null", HistoryFinder.find(folder.resolve("m.nfm").toString(), candidates) == null);
        check("no candidates give null", HistoryFinder.find("x.nfm", new String[0]) == null);

        Path asFolder = Files.createDirectory(folder.resolve("c.csv"));
        asFolder.toFile().deleteOnExit();
        check("a folder is skipped", HistoryFinder.find("x.nfm", new String[]{asFolder.toString()}) == null);
    }
}

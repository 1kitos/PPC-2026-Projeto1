package benchmark.dataset;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

public class DatasetLoader {

    public List<String> loadBySizeClass(Path jsonFile, String sizeClass, int limit) throws IOException {
        List<String> result = new ArrayList<>(limit);

        try (Stream<String> lines = Files.lines(jsonFile, StandardCharsets.UTF_8)) {
            var iterator = lines.iterator();
            while (iterator.hasNext() && result.size() < limit) {
                String line = iterator.next();
                int len = line.length();

                boolean matches = switch (sizeClass) {
                    case "SMALL" -> len >= 300 && len <= 700;
                    case "MEDIUM" -> len >= 1500 && len <= 3000;
                    case "LARGE" -> len >= 7000;
                    default -> throw new IllegalArgumentException("Unknown sizeClass: " + sizeClass);
                };

                if (matches) {
                    result.add(line);
                }
            }
        }

        if (result.size() < limit) {
            throw new IllegalStateException(
                "Dataset only has " + result.size() + " items for " + sizeClass + ", needed " + limit
            );
        }

        return result;
    }

    public List<String> prepareDiskFiles(Path jsonFile, Path outputDir, int count) throws IOException {
        Files.createDirectories(outputDir);
        List<String> filePaths = new ArrayList<>(count);

        // Usa eventos pequenos/médios para que o tempo de I/O domine sobre o CPU
        List<String> events = loadBySizeClass(jsonFile, "SMALL", count);

        for (int i = 0; i < count; i++) {
            Path filePath = outputDir.resolve("event_" + i + ".json");
            if (!Files.exists(filePath)) {
                Files.writeString(filePath, events.get(i), StandardCharsets.UTF_8);
            }
            filePaths.add(filePath.toString());
        }

        return filePaths;
    }
}
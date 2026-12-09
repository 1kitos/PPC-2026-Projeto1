package benchmark.workload;

import java.util.HashMap;
import java.util.Map;

public class TextProcessingTask implements Workload<String, Integer> {

    @Override
    public Integer process(String text) {
        Map<String, Integer> wordCounts = new HashMap<>();

        for (String word : text.toLowerCase().split("\\W+")) {
            if (!word.isBlank()) {
                wordCounts.merge(word, 1, Integer::sum);
            }
        }

        return wordCounts.size();
    }
}

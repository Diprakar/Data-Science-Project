library(tidyverse)
library(tidytext)
library(textclean)
library(textstem)
library(cluster)
library(factoextra)
library(wordcloud)
library(reshape2)

process_text <- function(text) {
  text <- replace_contraction(text)
  text <- str_replace_all(text, "[^[:ascii:]]", "")
  text <- tolower(text)
  text <- str_replace_all(text, "http\\S+|www\\S+", "")
  text <- str_replace_all(text, "[^a-z\\s]", " ")
  text <- str_squish(text)
  return(text)
}

llm_corpus <- read.csv("F:/Fall 25-26/DS/finalproject/llm_corpus.csv", stringsAsFactors = FALSE) %>%
  mutate(source = "LLM") %>%
  mutate(doc_id = paste0("LLM_", row_number()))

human_corpus <- read.csv("F:/Fall 25-26/DS/finalproject/human_corpus.csv", stringsAsFactors = FALSE) %>%
  mutate(source = "Human") %>%
  mutate(doc_id = paste0("Human_", row_number()))

full_corpus <- bind_rows(llm_corpus, human_corpus) %>%
  mutate(Abstract = process_text(Abstract))

data("stop_words")

tidy_tokens <- full_corpus %>%
  unnest_tokens(word, Abstract) %>%
  anti_join(stop_words, by = "word") %>%
  mutate(word_lemma = lemmatize_words(word)) %>%
  mutate(word_lemma = ifelse(
    nchar(word_lemma) > 5 & str_detect(word_lemma, "ly$"), 
    str_sub(word_lemma, 1, -3), 
    word_lemma
  )) %>%
  mutate(word_lemma = case_when(
    word_lemma == "datum" ~ "data",
    TRUE ~ word_lemma
  )) %>%
  filter(nchar(word_lemma) > 2)

doc_tfidf <- tidy_tokens %>%
  count(doc_id, word_lemma, sort = TRUE) %>%
  bind_tf_idf(word_lemma, doc_id, n)

word_proportions <- tidy_tokens %>%
  count(source, word_lemma) %>%
  group_by(source) %>%
  mutate(total = sum(n)) %>%
  ungroup() %>%
  mutate(proportion = n / total)

cfs_data <- word_proportions %>%
  select(source, word_lemma, proportion) %>%
  pivot_wider(names_from = source, values_from = proportion, values_fill = list(proportion = 0.000001)) %>%
  mutate(cfs_score = LLM / Human) %>%
  arrange(desc(cfs_score))

llm_cfs <- cfs_data %>%
  slice_max(cfs_score, n = 20)

ggplot(llm_cfs, aes(cfs_score, reorder(word_lemma, cfs_score))) +
  geom_col(fill = "darkred") +
  labs(
    title = "Top Contrastive Terms (LLM vs Human)", 
    x = "Contrastive Score (Higher = More Frequent in LLM)", 
    y = NULL
  ) +
  theme_minimal()

human_cfs <- cfs_data %>%
  slice_min(cfs_score, n = 20)

ggplot(human_cfs, aes(cfs_score, reorder(word_lemma, -cfs_score))) +
  geom_col(fill = "darkblue") +
  labs(
    title = "Top Contrastive Terms (Human vs LLM)", 
    x = "Contrastive Score (Lower = More Frequent in Human)", 
    y = NULL
  ) +
  theme_minimal()

dtm_wide <- doc_tfidf %>%
  select(doc_id, word_lemma, tf_idf) %>%
  group_by(word_lemma) %>%
  filter(n() > 2) %>%
  ungroup() %>%
  pivot_wider(names_from = word_lemma, values_from = tf_idf, values_fill = 0)

dtm_matrix <- as.matrix(dtm_wide[, -1])
rownames(dtm_matrix) <- dtm_wide$doc_id

set.seed(123)
kmeans <- kmeans(dtm_matrix, centers = 2, nstart = 25)

fviz_cluster(kmeans, data = dtm_matrix,
             palette = c("#2E9FDF", "#E7B800"),
             geom = "point",
             ellipse.type = "convex",
             ggtheme = theme_minimal(),
             main = "K-Means Results (Cluster 1 vs Cluster 2)")

dist_matrix <- dist(dtm_matrix, method = "euclidean")
hierarchical <- hclust(dist_matrix, method = "ward.D2")
sub_grp <- cutree(hierarchical, k = 2)

fviz_dend(hierarchical, k = 2,
          cex = 0.4,
          k_colors = c("#E7B800", "#2E9FDF"),
          rect = TRUE,
          main = "Hierarchical Clustering Dendrogram",
          ylim = c(0, max(hierarchical$height)*1.1))

hierarchical_clusters <- data.frame(doc_id = names(sub_grp), cluster = sub_grp)

top_words_hierarchical <- tidy_tokens %>%
  inner_join(hierarchical_clusters, by = "doc_id") %>%
  count(cluster, word_lemma) %>%
  group_by(cluster) %>%
  mutate(tf = n / sum(n)) %>%
  slice_max(tf, n = 10) %>%
  ungroup() %>%
  mutate(cluster = as.factor(cluster))

ggplot(top_words_hierarchical, aes(reorder_within(word_lemma, tf, cluster), tf, fill = cluster)) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~cluster, scales = "free") +
  scale_x_reordered() +
  coord_flip() +
  labs(title = "Top 10 Words per Hierarchical Cluster", x = NULL, y = "Term Frequency") +
  theme_minimal()

cloud_hierarchical_1 <- tidy_tokens %>%
  inner_join(hierarchical_clusters, by = "doc_id") %>%
  filter(cluster == 1) %>%
  count(word_lemma, sort = TRUE)

wordcloud(words = cloud_hierarchical_1$word_lemma, freq = cloud_hierarchical_1$n, min.freq = 2,
          max.words = 50, random.order = FALSE, colors = brewer.pal(8, "Dark2"),
          scale = c(3, 0.5))
title("Hierarchical Cluster 1 Word Cloud")

cloud_hierarchical_2 <- tidy_tokens %>%
  inner_join(hierarchical_clusters, by = "doc_id") %>%
  filter(cluster == 2) %>%
  count(word_lemma, sort = TRUE)

wordcloud(words = cloud_hierarchical_2$word_lemma, freq = cloud_hierarchical_2$n, min.freq = 2,
          max.words = 50, random.order = FALSE, colors = brewer.pal(8, "Dark2"),
          scale = c(2.5, 0.5))
title("Hierarchical Cluster 2 Word Cloud")

kmeans_clusters <- data.frame(doc_id = names(kmeans$cluster), cluster = kmeans$cluster)

top_words_kmeans <- tidy_tokens %>%
  inner_join(kmeans_clusters, by = "doc_id") %>%
  count(cluster, word_lemma) %>%
  group_by(cluster) %>%
  mutate(tf = n / sum(n)) %>%
  slice_max(tf, n = 10) %>%
  ungroup() %>%
  mutate(cluster = as.factor(cluster))

ggplot(top_words_kmeans, aes(reorder_within(word_lemma, tf, cluster), tf, fill = cluster)) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~cluster, scales = "free") +
  scale_x_reordered() +
  coord_flip() +
  labs(title = "Top 10 Words per K-Means Cluster", x = NULL, y = "Term Frequency") +
  theme_minimal()

cloud_kmeans_1 <- tidy_tokens %>%
  inner_join(kmeans_clusters, by = "doc_id") %>%
  filter(cluster == 1) %>%
  count(word_lemma, sort = TRUE)

wordcloud(words = cloud_kmeans_1$word_lemma, freq = cloud_kmeans_1$n, min.freq = 2,
          max.words = 50, random.order = FALSE, colors = brewer.pal(8, "Dark2"),
          scale = c(2.5, 0.5))
title("K-Means Cluster 1 Word Cloud")

cloud_kmeans_2 <- tidy_tokens %>%
  inner_join(kmeans_clusters, by = "doc_id") %>%
  filter(cluster == 2) %>%
  count(word_lemma, sort = TRUE)

wordcloud(words = cloud_kmeans_2$word_lemma, freq = cloud_kmeans_2$n, min.freq = 2,
          max.words = 50, random.order = FALSE, colors = brewer.pal(8, "Dark2"),
          scale = c(3.5, 0.5))
title("K-Means Cluster 2 Word Cloud")

sil_kmeans <- silhouette(kmeans$cluster, dist(dtm_matrix))
mean_sil_kmeans <- mean(sil_kmeans[, 3])

sil_hc <- silhouette(sub_grp, dist(dtm_matrix))
mean_sil_hc <- mean(sil_hc[, 3])

cat("Average Silhouette Width (K-Means):", mean_sil_kmeans, "\n")
cat("Average Silhouette Width (Hierarchical):", mean_sil_hc, "\n")
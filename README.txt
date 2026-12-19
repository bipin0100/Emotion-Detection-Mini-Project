Datasets used in the Emotion Detection mini project (CORE-111)

Source: GoEmotions, Google Research (Reddit comments labelled by human annotators).

train.tsv, dev.tsv, test.tsv, emotions.txt   original GoEmotions files (columns: text, label ids, comment id; 27 = neutral)
train_4class.csv      31,252 sentences used for training
validation_4class.csv  3,893 sentences used to tune settings and choose the best model
test_4class.csv        3,917 sentences used once for the final scores
own_test_set_50.csv       50 sentences written for this project (text,label)
results.json           all scores produced by train.py

Four-class files have the columns text,label with the labels happy, sad, angry, neutral.
The Reddit comments are real user text and contain some strong language.

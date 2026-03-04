import tensorflow as tf

image_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Conv2D(8, 3, activation="relu"),
    tf.keras.layers.MaxPool2D(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

video_input = tf.keras.layers.Input(shape=(24, 224, 224, 3))
x = tf.keras.layers.TimeDistributed(tf.keras.layers.Conv2D(4, 3, activation="relu"))(video_input)
x = tf.keras.layers.TimeDistributed(tf.keras.layers.GlobalAveragePooling2D())(x)
x = tf.keras.layers.LSTM(8)(x)
video_output = tf.keras.layers.Dense(1, activation="sigmoid")(x)
video_model = tf.keras.Model(video_input, video_output)

audio_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Conv2D(8, 3, activation="relu"),
    tf.keras.layers.MaxPool2D(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

image_model.save(r"d:\deepfake\deepfake-detection\backend\model\hybrid_cnn_vit_image_model.h5")
video_model.save(r"d:\deepfake\deepfake-detection\backend\model\hybrid_cnn_vit_lstm_video_model.h5")
audio_model.save(r"d:\deepfake\deepfake-detection\backend\model\audio_spectrogram_model.h5")
print("done")

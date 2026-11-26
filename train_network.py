# first neural network with keras tutorial
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np

def retrain_network(img_width, img_height):
    train_dir = 'data/training_set'
    val_dir = 'data/validation_set'

    batch_size = 32

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=12,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.08,
        brightness_range=(0.9, 1.1),
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )

    classifier = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(img_width, img_height, 3)),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(4, activation='softmax')
    ])

    classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print(classifier.summary())

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1)
    ]

    history = classifier.fit(
        train_generator,
        epochs=60,
        validation_data=val_generator,
        callbacks=callbacks
    )

    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['train_loss', 'val_loss'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('loss_plot.png')
    plt.clf()

    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.legend(['train_acc', 'val_acc'])
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.savefig('accuracy_plot.png')
    plt.clf()

    classifier.save("classifier_second.h5")
    return classifier

def load_saved_model(model_name):
    classifier=load_model(model_name)  
    print(classifier.summary())
    return classifier

def test_trained_network(classifier,img_width, img_height):
    test_datagen = ImageDataGenerator(rescale=1. / 255)
    val_datagen = ImageDataGenerator(rescale=1. / 255)


    val_generator = \
        val_datagen.flow_from_directory('data/validation_set'
            , target_size=(img_width, img_height), batch_size=32, class_mode='categorical')


    test_generator = \
        test_datagen.flow_from_directory('data/test'
            , target_size=(img_width, img_height), batch_size=32, class_mode='categorical')

    test_per_class=20

    test_generator = test_datagen.flow_from_directory(
        directory='data/test',
        target_size=(img_width, img_height),
        color_mode="rgb",
        batch_size=test_per_class,
        class_mode="categorical",
        shuffle=False)

    STEP_SIZE_VAL=val_generator.n//val_generator.batch_size
    scores_val=classifier.evaluate(val_generator,
    steps=STEP_SIZE_VAL)
    print("validation accuracy = ", scores_val[1])

    STEP_SIZE_TEST=test_generator.n//test_generator.batch_size
    scores_test=classifier.evaluate(test_generator,
    steps=STEP_SIZE_TEST)
    print("test accuracy = ", scores_test[1])


def predict_class_file(classifier, img_str, img_width, img_height):
    img = image.load_img(img_str, target_size=(img_width, img_height))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    pred = classifier.predict(x)
    classes = np.argmax(pred, axis=-1)
    class_names = ("carton", "glass", "metal", "plastic")

    print(classes[0], class_names[classes[0]], pred[0])
    return classes[0], class_names[classes[0]]

def main():
    img_width=64
    img_height=64

#   UNCOMMENT WHEN YOU WAN TO LOAD A MODEL INSTEAD OF TRAINING A NEW ONE
    #classifier=load_saved_model("classifier.h5") 
#   UNCOMMENT WHEN YOU WANT TO TRAIN A MODEL INSTEAD OF LOADING
    classifier=retrain_network(img_width, img_height) 
    
    test_trained_network(classifier,img_width, img_height)
    class_code,class_name=predict_class_file(classifier,"current_image.png",img_width, img_height)


if __name__ == '__main__':
    main()  
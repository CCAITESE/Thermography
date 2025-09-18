# -*- coding: utf-8 -*-
"""
Created on Fri Apr  5 07:51:09 2024

@author: Jacob
"""

import json
import math
import os
import cv2
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from keras import layers
from keras.callbacks import Callback, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical
from keras.models import Sequential
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix
import scipy
from tqdm import tqdm
import gc
from functools import partial
from sklearn import metrics
from collections import Counter
import itertools
import warnings
warnings.simplefilter("ignore")



from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os

def Dataset_loader(DIR, RESIZE):
    IMG = []
    read = lambda imname: np.asarray(Image.open(imname).convert("RGB"))
    for IMAGE_NAME in os.listdir(DIR):
        PATH = os.path.join(DIR, IMAGE_NAME)
        _, ftype = os.path.splitext(PATH)
        if ftype in [".png", ".jpg", ".jpeg"]:  # Filtra formatos comunes de imágenes
            img = read(PATH)
            img = cv2.resize(img, (RESIZE, RESIZE))          
            IMG.append(np.array(img))           
    return IMG

# Cargar imágenes y etiquetas
artrosis_train = np.array(Dataset_loader('Bd/Arthrosis', 224))
artritis_train = np.array(Dataset_loader('Bd/Arthritis', 224))
artrosis_test = np.array(Dataset_loader('Bd/test-arthrosis', 224))
artritis_test = np.array(Dataset_loader('Bd/test-arthritis', 224))
sanos_train = np.array(Dataset_loader('Bd/Healthy', 224))
sanos_test = np.array(Dataset_loader('Bd/Healthy-test', 224))

# Etiquetas
artrosis_train_label = np.zeros(len(artrosis_train))
artritis_train_label = np.ones(len(artritis_train))
sanos_train_label = np.full(len(sanos_train), 2)
artrosis_test_label = np.zeros(len(artrosis_test))
artritis_test_label = np.ones(len(artritis_test))
sanos_test_label = np.full(len(sanos_test), 2)

# Combinar datos y etiquetas
x_train = np.concatenate((artritis_train, artrosis_train, sanos_train), axis=0)
x_test = np.concatenate((artritis_test, artrosis_test, sanos_test), axis=0)
y_train = np.concatenate((artrosis_train_label, artritis_train_label, sanos_train_label), axis=0)
y_test = np.concatenate((artrosis_test_label, artritis_test_label, sanos_test_label), axis=0)

# Aleatorizar datos de entrenamiento y prueba
s_train = np.arange(x_train.shape[0])
np.random.shuffle(s_train)
x_train = x_train[s_train]
y_train = y_train[s_train]

s_test = np.arange(x_test.shape[0])
np.random.shuffle(s_test)
x_test = x_test[s_test]
y_test = y_test[s_test]

# Convertir etiquetas a categóricas
y_train = to_categorical(y_train, num_classes=3)
y_test = to_categorical(y_test, num_classes=3)

# Dividir conjunto de entrenamiento en entrenamiento y validación
x_train, x_val, y_train, y_val = train_test_split(   
    x_train, y_train, 
    test_size=0.2, 
    train_size=0.8,
    random_state=11
)

# Visualización de imágenes
fig, axs = plt.subplots(3, 4, figsize=(12, 12))
fig.suptitle("Sample images from the Train set")
class_names = ['Arthrosis', 'Arthritis', 'Healthy']
for i, ax in enumerate(axs.flat):
    ax.imshow(x_train[i].astype("uint8"))
    label = class_names[np.argmax(y_train[i])]
    ax.set_title(label)
    ax.axis("off")
plt.show()


# Configurar generador de datos
BATCH_SIZE = 16

# Normalizar los datos al rango [0, 1] si aún no se ha hecho
x_train = x_train.astype('float32') / 255.0
x_val = x_val.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Generador de datos de entrenamiento sin reescalar
train_datagen = ImageDataGenerator(
    zoom_range=0.2,
    rotation_range=90,
    horizontal_flip=True,
    vertical_flip=True
)

train_generator = train_datagen.flow(
    x_train, 
    y_train,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Generador de validación sin reescalar
val_datagen = ImageDataGenerator()

val_generator = val_datagen.flow(
    x_val,
    y_val,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Generador de prueba sin reescalar
test_datagen = ImageDataGenerator()

test_generator = test_datagen.flow(
    x_test,
    y_test,
    batch_size=BATCH_SIZE,
    shuffle=False
)


############################################################################
############   MODELO    ###################################################
############################################################################


def build_model(backbone, lr = 1e-6):
    model = Sequential()
    model.add(backbone)
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.BatchNormalization())  # Ajustada antes de Dropout
    model.add(layers.Dropout(0.3))  # Ajustado a 0.3
    model.add(layers.Dense(1024, activation='relu'))
    model.add(layers.Dense(3, activation='softmax'))
    
    return model

resnet = DenseNet201(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

for layer in resnet.layers[-30:]:  # Descongelar las últimas 10 capas
    layer.trainable = True

model = build_model(resnet ,lr = 1e-6)
model.build()
model.summary()

######### Compilar ###########
model.compile(
    loss='categorical_crossentropy',  # Si las etiquetas son enteros
    optimizer=Adam(learning_rate=1e-6),
    metrics=['accuracy']
)


###############################################
######## Entrenamiento y Evaluacióm ###########
##############################################
learn_control = ReduceLROnPlateau(monitor='val_acc', patience=5,
                                  verbose=1,factor=0.2, min_lr=1e-7)

#--versiones anteriores de keras 2.11.0

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Definir callbacks para detener el entrenamiento temprano y reducir el learning rate si es necesario
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)

# Usar fit_generator porque en TensorFlow 2.1.0 todavía es necesario
#history = model.fit_generator(
#    train_generator.flow(x_train, y_train, batch_size=BATCH_SIZE),
#    epochs=300,  # Puedes ajustar este número según tus necesidades
#    callbacks=[early_stopping, reduce_lr],
#    steps_per_epoch=len(x_train) // BATCH_SIZE,
#    validation_steps=len(x_val) // BATCH_SIZE,
#    verbose=1

#history = model.fit_generator(
#    train_generator.flow(x_train, y_train, batch_size=BATCH_SIZE),
#  validation_data=(x_val, y_val),
# )

#------ version 3.1.1 de Keras
tensorboard = TensorBoard(log_dir="logs")
history = model.fit(
    x_train, y_train,  
    batch_size=BATCH_SIZE,
    epochs=200, 
    validation_data=(x_val, y_val),
    callbacks=[tensorboard,learn_control,reduce_lr]
) 

# Evaluación en el conjunto de prueba
test_loss, test_accuracy = model.evaluate(x_test / 255.0, y_test, batch_size=16)
print(f"Accuracy del modelo con convoluciones separables profundas en el conjunto de prueba: {test_accuracy * 100:.2f}%")

#### ### ### ### --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

# Guardamos el modelo
model.save("Modelo_Entrenado_Resnet_Entrenado.keras")

# Guardamos el historial de entrenamiento
np.save('history resnet entrenado.npy',history.history)

# Para recuperarlo
history = np.load('history resnet entrenado.npy',allow_pickle='TRUE').item()

#Para recuperar el modelo guardado 
model = keras.models.load_model('Modelo_Entrenado_Resnet_Entrenado.keras')

############### Visualización de resultados de entrenamiento ###########
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix

# Crear DataFrame del historial
history_df = pd.DataFrame(history)

# Configurar tamaño de la figura
plt.figure(figsize=(12, 5))

# Subgráfico 1: Pérdida vs Pérdida de validación
plt.subplot(1, 2, 1)
plt.plot(history_df['loss'], label='Training Loss', color='blue')
plt.plot(history_df['val_loss'], label='Validation Loss', color='orange')
plt.title('Training and Validation Loss', fontsize=14)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.grid(True)
plt.legend()

# Subgráfico 2: Precisión vs Precisión de validación
plt.subplot(1, 2, 2)
plt.plot(history_df['accuracy'], label='Training Accuracy', color='green')
plt.plot(history_df['val_accuracy'], label='Validation Accuracy', color='red')
plt.title('Training and Validation Accuracy', fontsize=14)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(True)
plt.legend()

# Ajustar diseño y mostrar
plt.tight_layout()
plt.show()



####################### Predicción ##########################
y_val_pred = model.predict(x_val)


######### Resultados
accuracy_score(np.argmax(y_val, axis=1), np.argmax(y_val_pred, axis=1))


y_pred = model.predict(x_test)

accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))


classification_report = classification_report(np.argmax(y_test, axis=1), np.argmax(y_pred, axis=1))

#steps = 5
#predictions = []

#keras 2.1
#for i in tqdm(range(steps)):
#    preds = model.predict_generator(train_generator.flow(x_test, batch_size=BATCH_SIZE, shuffle=False),
#                                    steps = len(x_test)/BATCH_SIZE)
    
#    predictions.append(preds)
#    gc.collect()

#keras 3.1
# 2a Opción por si el modelo no tienen el método predict_generator

# Configurar los pasos para cubrir todo el conjunto de prueba
steps = len(x_test) // BATCH_SIZE
if len(x_test) % BATCH_SIZE != 0:
    steps += 1

# Predicción en el conjunto de prueba sin TTA
y_pred = model.predict(test_generator, steps=steps)

####################### Validacion del modelo guardado y recuperado
np.testing.assert_allclose(
    model.predict(x_test), model.predict(x_test)
)

############### Matriz de confusion ########
from sklearn.metrics import confusion_matrix
import itertools
import matplotlib.pyplot as plt

# Función para graficar la matriz de confusión
def plot_confusion_matrix(cm, classes,
                          normalize=False,
                          title='Confusion matrix',
                          cmap=plt.cm.Blues):
    """
    Esta función imprime y grafica la matriz de confusión.
    Normalización puede aplicarse ajustando `normalize=True`.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Confusion Matrix Normalized")
    else:
        print('Confusion Matrix')  # Not Normalized

    print(cm)

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=55)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('Real')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()
    
    
# Si `x_test` tiene más muestras que `y_test`
#if len(x_test) > len(y_test):
#    x_test = x_test[:len(y_test)]
# Si `y_test` tiene más muestras que `x_test`
#elif len(y_test) > len(x_test):
#    y_test = y_test[:len(x_test)]

# Asegurarse de que y_pred y y_test tengan la misma longitud
y_pred_tta = np.mean(y_pred, axis=0) if len(y_pred) > len(y_test) else y_pred

# Etiquetas de las clases (Artrosis, Artritis, Sanos)
cm_plot_label = ['Arthrosis', 'Arthritis', 'Healthy']

# Calcular la matriz de confusión
cm = confusion_matrix(np.argmax(y_test, axis=1), np.argmax(y_pred_tta, axis=1))

# Mostrar la matriz de confusión sin normalización
plot_confusion_matrix(cm, cm_plot_label, title='Confusion Matriz for Arthritis, Arthrosis and Healthy')

# Mostrar la matriz de confusión con normalización
plot_confusion_matrix(cm, cm_plot_label, normalize=True, title='Confusion Matriz for Arthritis, Arthrosis and Healthy Normalized')



print(f"Cantidad de muestras en x_test: {len(x_test)}")
print(f"Cantidad de muestras en y_test: {len(y_test)}")


################
############# Reporte de clasificación ##############
################
from sklearn.metrics import classification_report

# Etiquetas de las clases (Artrosis, Artritis, Sanos)
cm_plot_label = ['Arthrosis', 'Arthritis', 'Healthy']

# Reporte de clasificación
report = classification_report(np.argmax(y_test, axis=1), np.argmax(y_pred_tta, axis=1), target_names=cm_plot_label)
print(report)


##Precision (Precisión): Qué proporción de las predicciones positivas son correctas.
##Recall (Sensibilidad): Qué proporción de los casos positivos reales fueron predichos correctamente.
##F1-Score: La media armónica de precisión y recall
##Support: El número de verdaderos ejemplos de cada clase en el conjunto de datos.




################################
########## ROC y AUC ###############
################################
from sklearn.metrics import roc_curve, auc

# Número de clases: Artrosis, Artritis, Sanos
n_classes = 3

# Calculamos la curva ROC y el AUC para cada clase
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test[:, i], y_pred_tta[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Clase {cm_plot_label[i]} AUC = {roc_auc:.3f}')

# Línea de referencia diagonal
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multiclass ROC Curve')
plt.legend(loc='best')
plt.show()


################
# Metricas
################
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from math import sqrt

RMSE = float(format(np.sqrt(mean_squared_error(y_test, np.round(y_pred))),'.3f'))
MSE = mean_squared_error(y_test, np.round(y_pred))
MAE = mean_absolute_error(y_test, np.round(y_pred))
r2 = r2_score(y_test, np.round(y_pred))

print('RMSE =',RMSE, '\nMSE =',MSE, '\nMAE =',MAE, '\nR2 =', r2) 


### Con y_pred_tta
RMSE = float(format(np.sqrt(mean_squared_error(y_test, np.round(y_pred_tta))),'.3f'))
MSE = mean_squared_error(y_test, np.round(y_pred_tta))
MAE = mean_absolute_error(y_test, np.round(y_pred_tta))
r2 = r2_score(y_test, np.round(y_pred_tta))

print('RMSE =',RMSE, '\nMSE =',MSE, '\nMAE =',MAE, '\nR2 =', r2) 

################################
# Plot the scaled result
################################
import matplotlib.pyplot as plt

# Graficar predicciones vs valores reales mejorado
plt.figure(figsize=(8, 8))  # Tamaño de la figura

# Gráfico de dispersión con transparencia para mejor visualización
plt.scatter(np.argmax(y_test, axis=1), np.argmax(y_pred_tta, axis=1), alpha=0.4, color='blue', label='Predictions')

# Línea de referencia para la predicción perfecta
plt.plot([0, 2], [0, 2], color='red', lw=2, label='Perfect Prediction (y=x)')

# Etiquetas del gráfico
plt.xlabel('Real Values (y_test)', fontsize=12)
plt.ylabel('Predicted Values (y_pred)', fontsize=12)
plt.title('Comparative Real vs Predicted', fontsize=14)

# Limitar los ejes si es necesario (ajustar según el rango de tus datos)
plt.xlim([0, 2])
plt.ylim([0, 2])

# Mostrar leyenda
plt.legend()

# Mostrar la gráfica
plt.grid(True)  # Añadir cuadrícula para facilitar la visualización
plt.show()

""" 
#########################################################
Visualización del aprendizaje de las Red Convolucional
#########################################################
"""

# Activaciones intermedias
# Consisten en desplegar los mapas característicos que son salidas de varias capas de convolución o pooling
# en una red dada una cierta entrada
# La salida de una capa se llama a menudo su activación, la salida de la función de activación.
# Esto proporciona una vista de que tanto una entrada se descompone en diferentes filtros aprendidos por la
# red neuronal
model.summary()

img_path = "Bd/test-arthritis/01(5-1).jpg"

from keras.preprocessing import image
import keras.utils as image

img = image.load_img(img_path, target_size=(224, 224))
img_tensor = image.img_to_array(img)
img_tensor = np.expand_dims(img_tensor, axis=0)
img_tensor /= 255.

print(img_tensor.shape)

plt.imshow(img_tensor[0])
plt.show()

"""
#############################################
##  Visualización de Data Augmentation   ###
############################################
"""
i = 0
for batch in train_datagen.flow(img_tensor, batch_size=1):
    plt.figure(i)
    imgplot = plt.imshow(image.array_to_img(batch[0]))
    i += 1
    if i % 4 == 0:
        break
plt.show()

"""
#############################################
"""

from keras import models

model.summary()

densenet = model.layers[0]

summaryDesNet = densenet.summary()
print(summaryDesNet)

vgg16 = model.layers[0]
vgg16.summary()

# Extraer las salidas de las 8 capas de arriba
layer_outputs = [layer.output for layer in densenet.layers[:18]]
# Crea un model que regresará estas salidas, dada la entrada del modelo
activation_model = models.Model(inputs=densenet.input, outputs=layer_outputs)

# Regresa una lista de 5 arreglos numpym un arreglo por capa de activación
activations = activation_model.predict(img_tensor)

"""
##################
Las 5 predicciones más altas
#############
"""
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications import DenseNet201
DenseNet201.decode_predictions
decode_predictions = tensorflow.keras.applications.DenseNet201.decode_predictions

def get_img_array(img_path, img_size):
    
    img = Image.open(img_path)
    
    img = img.resize(size=img_size)
    print(f'format: {img.format}, shape: {img.size}, mode: {img.mode}')
    img_array = np.array(img).astype('float32')[:,:,:3]  # tiramos el canal alpha
    img_array = np.expand_dims(img_array, axis=0)
    return img, img_array

img_size = (224,224)
img,img_array =  get_img_array(img_path = img_path,    
                               img_size = img_size[:2])

scale = 1
img_array = img_array/scale
plt.imshow(img)
plt.axis('off')
plt.show()


K = 5
preds = densenet.predict(img_tensor)
decoded_predictions=decode_predictions(preds, top=5)[0]

print("{:10} {:20} {:10}".format('Id. clase', 'Nombre', 'Probabilidad'))
print(22*' -')
for decoded in decoded_predictions:
    print("{:10s} {:25s} {:0.5}".format(decoded[0], decoded[1], decoded[2]))



import matplotlib.cm as cm
from skimage.transform import resize
from PIL import Image

def show_hotmap (img, heatmap, title='Heatmap', alpha=0.6, cmap='jet', axisOnOff='off'):
    '''
    img     :    Image
    heatmap :    2d narray
    '''
    resized_heatmap=resize(heatmap, img.size)
    
    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.imshow(resized_heatmap, alpha=alpha, cmap=cmap)
    plt.axis(axisOnOff)
    plt.title(title)
    plt.show()


show_hotmap(img=img, heatmap=grad_cam, title=f'Grad Cam: {model.name}')

"""
###########################################################
"""


first_layer_activation = activations[0]
print(first_layer_activation.shape)

# tercer canal (2) canal de la activación de la primer capa en la imagen de prueba 
plt.matshow(first_layer_activation[0, :, :, 2], cmap='viridis')

# Visualicemos el 2o canal (1)
plt.matshow(first_layer_activation[0, :, :, 1], cmap='viridis')

# Visualicemos el 1er canal (0)
plt.matshow(first_layer_activation[0, :, :, 0], cmap='viridis')


# Visualización de cada canal en cada activación intermedia
layer_names = []
for layer in densenet.layers[:18]:
    layer_names.append(layer.name)


images_per_row = 16

for layer_name, layer_activation in zip(layer_names, activations):
    n_features = layer_activation.shape[-1]  # Número de características in en el mapa característico
    size = layer_activation.shape[1]
    
    n_cols = n_features // images_per_row # Acomoda los canales de activación en esta matriz
    display_grid = np.zeros((size * n_cols, images_per_row * size))
    
    for col in range(n_cols):
        for row in range(images_per_row):
            channel_image = layer_activation[0, :, :, col * images_per_row + row]
            channel_image -= channel_image.mean()
            channel_image /= channel_image.std()
            channel_image *= 64
            channel_image += 128
            channel_image = np.clip(channel_image, 0, 255).astype('uint8')
            display_grid[col * size : (col + 1) * size, row * size : (row + 1) * size] = channel_image
    
    scale = 1. / size
    plt.figure(figsize=(scale * display_grid.shape[1], scale * display_grid.shape[0]))
    plt.title(layer_name)
    plt.grid(False)
    plt.imshow(display_grid, aspect='auto', cmap='viridis')
    
## Para Densenet201
##import tensorflow.keras.backend as K
##layer_name = 'conv2_block1_1_conv'
##filter_index = 0
##layer_output = densenet.get_layer(layer_name).output
##loss = K.mean(layer_output[:, :, :, filter_index])


################################
################ Manejo de errores
################################
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Función para mostrar imágenes con las predicciones y clases reales
def show_misclassified_images(x_test, y_true_classes, y_pred_classes, cm_plot_labels):
    incorrect = np.where(y_pred_classes != y_true_classes)[0]
    print(f"Wrong Classified Total Images: {len(incorrect)}")
    
    for i in incorrect[:10]:  # Muestra las primeras 10 imágenes mal clasificadas
        plt.imshow(x_test[i])
        plt.title(f"Pred: {cm_plot_labels[y_pred_classes[i]]}, True: {cm_plot_labels[y_true_classes[i]]}")
        plt.show()

# Asumiendo que ya tienes tu modelo entrenado y las predicciones generadas
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# Matriz de confusión
cm = confusion_matrix(y_true_classes, y_pred_classes)
print("Confusion Matrix:\n", cm)

# Reporte de clasificación
print("Classification Report:\n", classification_report(y_true_classes, y_pred_classes))

# Visualización de las primeras 10 imágenes mal clasificadas
cm_plot_labels = ['Arthritis', 'Arthrosis', 'Healthy']  # Etiquetas de tus clases
show_misclassified_images(x_test, y_true_classes, y_pred_classes, cm_plot_labels)













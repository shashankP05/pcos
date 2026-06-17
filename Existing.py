import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, Bidirectional, LSTM, Dense, Dropout, Layer
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

# Custom attention layer
class Attention(Layer):
    def __init__(self):
        super(Attention, self).__init__()

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                 initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                 initializer="zeros")
        super(Attention, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)



def build_model(input_shape):

    inputs = Input(shape=input_shape)
    
    # Dilated Convolution layers
    x = Conv1D(filters=64, kernel_size=3, dilation_rate=1, padding='same', activation='relu')(inputs)
    x = Conv1D(filters=64, kernel_size=3, dilation_rate=2, padding='same', activation='relu')(x)
    x = Conv1D(filters=64, kernel_size=3, dilation_rate=4, padding='same', activation='relu')(x)
    
    # BiLSTM layer
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    
    # Attention Layer
    attention_output = Attention()(x)
    
    # Dense output
    x = Dense(64, activation='relu')(attention_output)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)  # Change activation and units for multi-class
    
    # Build model
    model = Model(inputs, outputs)
    return model


def Train1(X_train, y_train, X_test, y_test):
    input_shape = X_train[0].shape
    model = build_model(input_shape=input_shape)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model




from tensorflow.keras.models import load_model


def Test1(X_test,savefolder1):
    model = load_model(f'{savefolder1}/Dilated_CNN_Attention_BiLSTM.h5',custom_objects={
    'Attention': Attention})
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    


#%%%%%%%%%%%

import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dense, Dropout, Layer
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

# Custom attention layer
class Attention(Layer):
    def __init__(self):
        super(Attention, self).__init__()

    def build(self, input_shape):
        # input_shape: (batch_size, timesteps, features)
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                 initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                 initializer="zeros")
        super(Attention, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)          # (batch_size, timesteps, 1)
        a = K.softmax(e, axis=1)                      # (batch_size, timesteps, 1)
        output = x * a                                 # Apply attention weights
        return K.sum(output, axis=1)                   # Sum across timesteps



# Build the Model
def build_attention_bilstm(input_shape):
    inputs = Input(shape=input_shape)

    # BiLSTM layer
    x = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    
    # Attention layer
    attention_output = Attention()(x)
    
    # Dense output
    x = Dense(64, activation='relu')(attention_output)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)  # For binary classification
    
    # Build model
    model = Model(inputs, outputs)
    return model


def Train2(X_train,y_train,X_test,y_test):
    input_shape =X_train[0].shape
    model = build_attention_bilstm(input_shape=input_shape)  # Example: (timesteps, 1 feature)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model



from tensorflow.keras.models import load_model


def Test2(X_test,savefolder1):
    model = load_model(f'{savefolder1}/Attention_based_BiLSTM.h5',custom_objects={
    'Attention': Attention})
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    




#%%%%%%%%%



import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Bidirectional, LSTM, Dropout, Dense

def build_cnn_bilstm(input_shape):
    inputs = Input(shape=input_shape)

    # 1D Convolution Layer
    x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    # BiLSTM Layer
    x = Bidirectional(LSTM(64, return_sequences=False))(x)

    # Dropout and Dense for classification
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)  # Binary classification

    model = Model(inputs, outputs)
    return model


def Train3(X_train,y_train,X_test,y_test):
    input_shape =X_train[0].shape
    model = build_cnn_bilstm(input_shape=input_shape)  # Example: (timesteps, 1 feature)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model


from tensorflow.keras.models import load_model


def Test3(X_test,savefolder1):

    model = load_model(f'{savefolder1}/CNN_BiLSTM.h5')
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    




#%%%%%%%%%%%%%%%%%%%%
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, GRU, Dense, Dropout, Multiply, Permute, Lambda
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], input_shape[-1]),
                                 initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='att_bias', shape=(input_shape[-1],),
                                 initializer='zeros', trainable=True)
        self.u = self.add_weight(name='att_u', shape=(input_shape[-1],),
                                 initializer='glorot_uniform', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs):
        # Score calculation
        u_t = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        score = tf.tensordot(u_t, self.u, axes=1)
        attention_weights = tf.nn.softmax(score, axis=1)

        # Apply attention weights
        weighted_input = inputs * tf.expand_dims(attention_weights, axis=-1)
        output = tf.reduce_sum(weighted_input, axis=1)
        return output



def build_cnn_agru(input_shape):
    inputs = Input(shape=input_shape)

    x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    x = GRU(64, return_sequences=True)(x)

    x = AttentionLayer()(x)

    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)
    return model


def Train4(X_train,y_train,X_test,y_test):
    input_shape =X_train[0].shape
    model = build_cnn_agru(input_shape=input_shape)  # Example: (timesteps, 1 feature)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model


from tensorflow.keras.models import load_model


def Test4(X_test,savefolder1):
    model = load_model(f'{savefolder1}/CNN_AGRU.h5',custom_objects={
    'AttentionLayer': AttentionLayer})
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    


#%%%%%%%%%%%%%%%%%%%%%%%%%

import tensorflow as tf
from tensorflow.keras import layers, models

class TCNBlock(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, dilation_rate, dropout_rate=0.2):
        super(TCNBlock, self).__init__()
        self.conv1 = layers.Conv1D(filters, kernel_size, padding='causal', dilation_rate=dilation_rate, activation='relu')
        self.dropout1 = layers.Dropout(dropout_rate)
        self.conv2 = layers.Conv1D(filters, kernel_size, padding='causal', dilation_rate=dilation_rate, activation='relu')
        self.dropout2 = layers.Dropout(dropout_rate)
        self.downsample = layers.Conv1D(filters, 1, padding='same')  # for residual connection
        self.activation = layers.Activation('relu')

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.dropout1(x)
        x = self.conv2(x)
        x = self.dropout2(x)

        # Residual connection
        res = self.downsample(inputs)
        return self.activation(x + res)



def build_tcn_model(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = TCNBlock(64, kernel_size=3, dilation_rate=1)(inputs)
    x = TCNBlock(64, kernel_size=3, dilation_rate=2)(x)
    x = TCNBlock(64, kernel_size=3, dilation_rate=4)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs, outputs)
    return model


def Train5(X_train,y_train,X_test,y_test):
    input_shape =X_train[0].shape
    model = build_tcn_model(input_shape=input_shape)  # Example: (timesteps, 1 feature)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model


from tensorflow.keras.models import load_model


def Test5(X_test,savefolder1):
    model = load_model(f'{savefolder1}/TCN.h5',custom_objects={
    'TCNBlock': TCNBlock})
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    
















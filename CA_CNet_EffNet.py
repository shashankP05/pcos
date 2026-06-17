import tensorflow as tf
from tensorflow.keras import layers, models, backend as K

# ------------------ Coordinate Attention 1D ------------------ #
class CoordinateAttention1D(tf.keras.layers.Layer):
    def __init__(self, filters, reduction=32, **kwargs):
        super(CoordinateAttention1D, self).__init__(**kwargs)
        self.filters = filters
        self.reduction = reduction

    def build(self, input_shape):
        self.pool = tf.keras.layers.GlobalAveragePooling1D(keepdims=True)
        self.conv1 = tf.keras.layers.Conv1D(filters=self.filters // self.reduction, kernel_size=1, activation='relu')
        self.conv2 = tf.keras.layers.Conv1D(filters=self.filters, kernel_size=1, activation='sigmoid')

    def call(self, x):
        identity = x
        x_avg = self.pool(x)
        x = self.conv1(x_avg)
        x = self.conv2(x)
        return identity * x

# ------------------ Capsule Layer ------------------ #
class CapsuleLayer(tf.keras.layers.Layer):
    def __init__(self, num_capsules, dim_capsules, routings=3, **kwargs):
        super(CapsuleLayer, self).__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsules = dim_capsules
        self.routings = routings

    def build(self, input_shape):
        self.input_num_capsules = input_shape[1]
        self.input_dim_capsules = input_shape[2]
        self.W = self.add_weight(
            shape=[self.input_num_capsules, self.num_capsules, self.input_dim_capsules, self.dim_capsules],
            initializer='glorot_uniform', trainable=True
        )

    def call(self, inputs):
        inputs_expand = tf.expand_dims(inputs, 2)
        inputs_tiled = tf.tile(inputs_expand, [1, 1, self.num_capsules, 1])
        u_hat = tf.einsum('bijc, ijcd->bijd', inputs_tiled, self.W)

        b = tf.zeros_like(u_hat[:, :, :, 0])
        for i in range(self.routings):
            c = tf.nn.softmax(b, axis=2)
            s = tf.einsum('bijd,bij->bjd', u_hat, c)
            v = self.squash(s)
            if i < self.routings - 1:
                b += tf.einsum('bijd,bjd->bij', u_hat, v)
        return v

    def squash(self, s, axis=-1):
        s_squared_norm = tf.reduce_sum(tf.square(s), axis=axis, keepdims=True)
        scale = s_squared_norm / (1 + s_squared_norm)
        return scale * s / tf.sqrt(s_squared_norm + K.epsilon())

# ------------------ EfficientNet-like MBConv Block (1D) ------------------ #
# Mobile Inverted Bottleneck Convolution
def MBConv1D(x, expansion=6, filters=32, kernel_size=3, se_ratio=0.25):
    input_channels = x.shape[-1]
    expanded_channels = input_channels * expansion

    # Expand
    x = layers.Conv1D(expanded_channels, 1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Depthwise
    x = layers.DepthwiseConv1D(kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Squeeze & Excitation
    se = layers.GlobalAveragePooling1D()(x)
    se = layers.Dense(int(expanded_channels * se_ratio), activation='relu')(se)
    se = layers.Dense(expanded_channels, activation='sigmoid')(se)
    se = layers.Reshape((1, expanded_channels))(se)
    x = layers.Multiply()([x, se])

    # Project
    x = layers.Conv1D(filters, 1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return x

# ------------------ Final Model ------------------ #
def CA_CapsuleNet_EffNet(input_shape):
    inputs = layers.Input(shape=input_shape)

    # Initial Conv
    x = layers.Conv1D(32, kernel_size=3, strides=1, padding='same', activation='relu')(inputs)
    
    # MBConv Block
    x = MBConv1D(x, expansion=6, filters=64, kernel_size=3)

    # Coordinate Attention
    x = CoordinateAttention1D(64)(x)

    # More Conv
    x = layers.Conv1D(128, kernel_size=3, strides=2, padding='same', activation='relu')(x)

    # Primary Capsules
    x = layers.Reshape((-1, 8))(x)  # Make sure the last dim is divisible by 8

    # Digit Capsules
    capsule = CapsuleLayer(num_capsules=1, dim_capsules=16)(x)
    capsule = layers.Flatten()(capsule)
    output = layers.Dense(1, activation='sigmoid')(capsule)

    return models.Model(inputs, output)


def Train(X_train,y_train,X_test,y_test):
    input_shape =X_train[0].shape
    model = CA_CapsuleNet_EffNet(input_shape=input_shape)  # Example: (timesteps, 1 feature)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # model.summary()
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_data=(X_test, y_test),verbose=False)
    return model


from tensorflow.keras.models import load_model


def Test(X_test,savefolder1):

    model = load_model(f'{savefolder1}/CA_CNet_EffNet_proposed.h5',custom_objects={
    'CoordinateAttention1D': CoordinateAttention1D,
    'CapsuleLayer': CapsuleLayer})
    predictions = model.predict(X_test)
    predicted_classes = (predictions > 0.5).astype(int)
    
    return predicted_classes
    
    







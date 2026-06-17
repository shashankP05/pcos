import tensorflow as tf
from tensorflow.keras.layers import Layer, Conv2D, BatchNormalization, Activation, Add, Multiply, GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model

class ConvAttention(Layer):
    """Convolutional Attention Module"""
    def __init__(self, filters, reduction_ratio=16, **kwargs):
        super(ConvAttention, self).__init__(**kwargs)
        self.filters = filters
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        self.avg_pool = GlobalAveragePooling2D(keepdims=True)
        self.max_pool = lambda x: tf.reduce_max(x, axis=[1, 2], keepdims=True)

        # Shared MLP for channel attention
        reduced_filters = max(1, self.filters // self.reduction_ratio)
        self.conv1 = Conv2D(reduced_filters, kernel_size=1, activation='relu', padding='same')
        self.conv2 = Conv2D(self.filters, kernel_size=1, activation='sigmoid', padding='same')

        # Spatial attention conv layer
        self.spatial_conv = Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')

    def call(self, inputs):
        # Channel attention
        avg_out = self.avg_pool(inputs)
        max_out = self.max_pool(inputs)

        avg_out = self.conv2(self.conv1(avg_out))
        max_out = self.conv2(self.conv1(max_out))

        channel_out = avg_out + max_out

        # Spatial attention
        spatial_avg = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        spatial_max = tf.reduce_max(inputs, axis=-1, keepdims=True)
        spatial_out = tf.concat([spatial_avg, spatial_max], axis=-1)
        spatial_out = self.spatial_conv(spatial_out)

        # Combined attention
        attention = Multiply()([channel_out, spatial_out])
        return Multiply()([inputs, attention])

    def get_config(self):
        config = super(ConvAttention, self).get_config()
        config.update({
            'filters': self.filters,
            'reduction_ratio': self.reduction_ratio
        })
        return config



class Res2NetBlock(Layer):
    """Res2Net Block with Convolutional Attention"""
    def __init__(self, filters, scales=4, kernel_size=3, stride=1, expansion=4, **kwargs):
        super(Res2NetBlock, self).__init__(**kwargs)
        self.filters = filters
        self.scales = scales
        self.kernel_size = kernel_size
        self.stride = stride
        self.expansion = expansion

    def build(self, input_shape):
        in_channels = input_shape[-1]
        self.expanded_filters = self.filters * self.expansion

        # 1x1 conv to expand channels
        self.conv1 = Conv2D(self.expanded_filters, kernel_size=1, strides=self.stride, padding='same')
        self.bn1 = BatchNormalization()

        # Split into multiple scale convs
        self.scale_convs = []
        self.scale_bns = []
        split_channels = self.expanded_filters // self.scales
        for i in range(self.scales):
            if i == 0:
                self.scale_convs.append(None)
            else:
                conv = Conv2D(split_channels, kernel_size=self.kernel_size, strides=1,
                              padding='same', dilation_rate=i)
                self.scale_convs.append(conv)
                self.scale_bns.append(BatchNormalization())

        # 1x1 conv to squeeze channels
        self.conv3 = Conv2D(self.filters, kernel_size=1, padding='same')
        self.bn3 = BatchNormalization()

        # Attention module
        self.attention = ConvAttention(self.filters)

        # Shortcut
        if in_channels != self.filters or self.stride != 1:
            self.shortcut = Conv2D(self.filters, kernel_size=1, strides=self.stride, padding='same')
            self.bn_shortcut = BatchNormalization()
        else:
            self.shortcut = lambda x: x
            self.bn_shortcut = lambda x: x

    def call(self, inputs):
        residual = inputs

        # Expand channels
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = Activation('relu')(x)

        # Split and multi-scale conv
        split = tf.split(x, num_or_size_splits=self.scales, axis=-1)
        scale_outputs = []
        for i in range(self.scales):
            if i == 0:
                scale_out = split[i]
            else:
                scale_out = self.scale_convs[i](split[i])
                scale_out = self.scale_bns[i - 1](scale_out)
                scale_out = Activation('relu')(scale_out)

            if i > 0:
                scale_out = scale_out + scale_outputs[i - 1]
            scale_outputs.append(scale_out)

        # Concatenate scale outputs
        x = tf.concat(scale_outputs, axis=-1)

        # Squeeze channels
        x = self.conv3(x)
        x = self.bn3(x)

        # Attention
        x = self.attention(x)

        # Shortcut connection
        shortcut = self.shortcut(residual)
        shortcut = self.bn_shortcut(shortcut)

        x = Add()([x, shortcut])
        return Activation('relu')(x)

    def get_config(self):
        config = super(Res2NetBlock, self).get_config()
        config.update({
            'filters': self.filters,
            'scales': self.scales,
            'kernel_size': self.kernel_size,
            'stride': self.stride,
            'expansion': self.expansion
        })
        return config


def build_res2net_attention_model(input_shape,
                                  blocks=[3, 4, 6], filters=[64, 128, 256],
                                  scales=4, expansion=4):
    """Build Convolutional Attention-based Res2Net Model"""
    inputs = tf.keras.Input(shape=input_shape)

    # Initial conv layer
    x = Conv2D(64, kernel_size=7, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = tf.keras.layers.MaxPool2D(pool_size=3, strides=2, padding='same')(x)

    # Res2Net stages
    for stage in range(3):
        for block in range(blocks[stage]):
            stride = 2 if (stage > 0 and block == 0) else 1
            x = Res2NetBlock(filters=filters[stage], scales=scales,
                             stride=stride, expansion=expansion)(x)

    # Final layers
    x = GlobalAveragePooling2D()(x)
    # outputs = Dense(num_classes, activation='softmax')(x)

    return Model(inputs, x, name='Res2Net_Attention')

from tensorflow.keras.models import load_model

def build_res2net_attention_model_load(savefolder):

    # Load the model
    model = load_model(f'{savefolder}/CA_Res2Net.h5',custom_objects={
    'ConvAttention': ConvAttention,
    'Res2NetBlock': Res2NetBlock})
    
    return model
    


















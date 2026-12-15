import tensorflow as tf
from keras.models import Model
from keras.layers import Conv1D, Add, Dropout , Dense , Conv2D, Masking
from keras.layers import Input, Activation , Concatenate, LSTM ,  BatchNormalization, Reshape
from keras.layers import Multiply, GlobalAveragePooling2D

# =============================================================================
# ModiTraC
# =============================================================================


def Conv2D_swish_bn(x, N_filters, kernel, strides):

    x = Conv2D(N_filters, kernel, strides=strides, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("swish")(x)

    return x


def Conv1D_swish_bn(x, N_filters, kernel, strides):

    x = Conv1D(N_filters, kernel, strides=strides, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("swish")(x)

    return x


# serial 1 -> 3 -> 5 with the intermediate taps concatenated
def Inception_res_block(x, N_filters):

    short = Conv1D(N_filters, 1, strides = 1, padding="same")(x)

    x_Inc_1 = Conv1D_swish_bn(x, N_filters // 4, kernel= 1, strides= 1)
    x_Inc_2 = Conv1D_swish_bn(x_Inc_1, N_filters // 2, kernel= 3, strides= 1)
    x_Inc_3 = Conv1D_swish_bn(x_Inc_2, N_filters // 2, kernel= 5, strides= 1)

    x_conc = Concatenate(axis=-1)([x_Inc_1, x_Inc_2, x_Inc_3])
    x_conc = Conv1D(N_filters, 1, strides=1, padding="same")(x_conc)

    out = Add()([short,x_conc])
    out = BatchNormalization()(out)
    out = Activation("swish")(out)

    return out


# input-2 block: serial 1x1 -> (3,4) -> (kernel_base,4), BN after the final 1x1
def Inception_res_block_2D(x, N_filters, kernel_base):

    short = Conv2D(N_filters, (1, 1), strides = 1, padding="same")(x)

    x_Inc_1 = Conv2D_swish_bn(x, int(0.25*N_filters), kernel= (1, 1), strides= 1)
    x_Inc_2 = Conv2D_swish_bn(x_Inc_1, int(0.35*N_filters), kernel= (3, 4), strides= 1)
    x_Inc_3 = Conv2D_swish_bn(x_Inc_2, int(0.5*N_filters), kernel= (kernel_base, 4), strides= 1)

    x_conc = Concatenate(axis=-1)([x_Inc_1, x_Inc_2, x_Inc_3])

    # Final 1x1 Conv to reduce dimensions to N_filters
    x_conc = Conv2D(N_filters, 1, strides=1, padding="same")(x_conc)
    x_conc = BatchNormalization()(x_conc)

    out = Add()([short,x_conc])
    out = BatchNormalization()(out)
    out = Activation("swish")(out)

    return out


# input-3 block: two paths off the input, 5-way concat, squeeze-and-excite before the add
def block_2D_metadata(x, N_filters):

    short = Conv2D(N_filters, 1, strides = 1, padding="same")(x)

    # path 1
    x_start_1 = Conv2D_swish_bn(x, int(0.25*N_filters), kernel= (1,1), strides= 1)
    x_Inc_1 = Conv2D_swish_bn(x_start_1, int(0.25*N_filters), kernel= (1,3), strides= 1)
    x_Inc_2 = Conv2D_swish_bn(x_start_1, int(0.25*N_filters), kernel= (5,1), strides= 1)

    # path 2
    x_Inc_3 =  Conv2D_swish_bn(x, int(0.25*N_filters), kernel= (1,1), strides= 1)
    x_Inc_3_1 = Conv2D_swish_bn(x_Inc_3, int(0.25*N_filters), kernel= (5,1), strides= 1)
    x_Inc_3_2 = Conv2D_swish_bn(x_Inc_3_1, int(0.25*N_filters), kernel= (3,1), strides= 1)
    x_Inc_3_3 = Conv2D_swish_bn(x_Inc_3_2, int(0.5*N_filters), kernel= (1,3), strides= 1)

    x_conc = Concatenate(axis=-1)([x_Inc_1, x_Inc_2, x_Inc_3_1, x_Inc_3_2, x_Inc_3_3])

    # Final 1x1 Conv to reduce dimensions to N_filters
    x_conc = Conv2D(N_filters, 1, strides=1, padding="same")(x_conc)
    x_conc = BatchNormalization()(x_conc)

    # squeezing and exciting:
    s = GlobalAveragePooling2D()(x_conc)
    s = Dense(N_filters//8, activation="swish")(s)
    s = Dense(N_filters, activation="sigmoid")(s)
    x_conc = Multiply()([x_conc, Reshape((1,1,N_filters))(s)])

    out = Add()([short,x_conc])
    out = BatchNormalization()(out)
    out = Activation("swish")(out)

    return out


def ModiTraC_model_3inp(Inp_1 = 400, Inp_2 = 40, labels = 2, kernel_base = 9):

    # === input 1 section ====

    input_layer1 = Input((Inp_1,1), name='Input_1')

    x1 = Inception_res_block(input_layer1, 256)
    x1 = Conv1D_swish_bn(x1, 256, kernel=5, strides=2)
    x1 = tf.keras.layers.Bidirectional(LSTM(128, return_sequences=True))(x1)

    x1 = Inception_res_block(x1, 256 + 128)
    x1 = Conv1D_swish_bn(x1, 256 + 128, kernel=3, strides=2)
    x1 = tf.keras.layers.Bidirectional(LSTM(192, return_sequences=True))(x1)

    x1 = Inception_res_block(x1, 512)
    x1 = Conv1D_swish_bn(x1, 512, kernel=3, strides=2)
    x1 = tf.keras.layers.Bidirectional(LSTM(256, return_sequences=True))(x1)

    # rigid uniform mapping of the signal onto the base grid
    x1 = Reshape((Inp_2, int(x1.shape[1]*x1.shape[-1]/Inp_2)))(x1)

    # === input 2 section ====

    input_layer2 = Input((Inp_2,4,1), name='Input_2')
    masked_input = Masking(mask_value=0.0)(input_layer2)
    x2 = Inception_res_block_2D(masked_input, 128, kernel_base)
    x2 = Inception_res_block_2D(x2, 128, kernel_base)
    x2 = Reshape((x2.shape[-3], x2.shape[-2] * x2.shape[-1]))(x2)

    # === input 3 section ====

    input_layer3 = Input((Inp_2,3,1), name='Input_3')
    x3 = block_2D_metadata(input_layer3, 128)
    x3 = block_2D_metadata(x3, 256)
    x3 = Reshape((x3.shape[-3], x3.shape[-2] * x3.shape[-1]))(x3)

    # === analyze inputs 3 and 2 section ====

    x_con_23 = Concatenate(axis = -1)([x2, x3])
    x_con_23 = Dense(512 + 256)(x_con_23)
    x_con_23 = BatchNormalization()(x_con_23)
    x_con_23 = Activation("swish")(x_con_23)
    x_con_23 = Inception_res_block(x_con_23, 512)
    x_con_23 = tf.keras.layers.Bidirectional(LSTM(256, return_sequences=True))(x_con_23)

    # === connect everything together for final analysis ===

    x_con = Concatenate(axis=-1)([x1, x_con_23])

    x_con = Dense(1024)(x_con)
    x_con = BatchNormalization()(x_con)
    x_con = Activation("swish")(x_con)
    x_con = Dropout(0.2)(x_con)

    x_con = Dense(1024)(x_con)
    x_con = BatchNormalization()(x_con)
    x_con = Activation("swish")(x_con)
    x_con = Dropout(0.2)(x_con)

    x_LSTM = tf.keras.layers.Bidirectional(LSTM(256, return_sequences=True))(x_con)

    out_2 = Dense(labels, activation="softmax")(x_LSTM)

    model = Model(inputs = [input_layer1, input_layer2, input_layer3] , outputs = [out_2])

    return model
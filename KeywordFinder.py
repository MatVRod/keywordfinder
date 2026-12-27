from operator import truediv

import numpy as np

# Defining dictionary
CharToASCII = {chr(i): ord(chr(i).lower()) for i in range(128)}

# Imports stopping words and converts
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

#Converts stopping words to applicable format
stop_words = set(stopwords.words('english'))
ascii_stopwords = {tuple(map(ord, w)) for w in stop_words}


# Determines if a vector exists in a matrix
def existsInMatrix(Matrix, vector):
    if len(vector) + 1 > Matrix.shape[0]:
        return False, 0

    for column in range(Matrix.shape[1]):
        index = 0
        while index < len(vector):
            if Matrix[index + 1, column] != vector[index]:
                break
            index += 1
        else:
            if index + 1 >= Matrix.shape[0] or Matrix[index + 1, column] == 0:
                return True, column
    return False, 0

# Tests if vector is applicable word or not, adds vector to scoring matrix, and resizes scoring matrix accordingly
def append(Matrix, vector):
    #Stores the height and width of existing matrix
    height, width = Matrix.shape

    boolean, column = existsInMatrix(Matrix, vector)

    #Returns the matrix, appending nothing, if the word detected is a stop word
    if tuple(vector.tolist()) in ascii_stopwords:
        return Matrix

    #Updates count of a vector that already exists in the matrix
    elif boolean:
        Matrix[0, column] += 1
        return Matrix

    #Pads matrix for long vector and appends it to the list
    elif (len(vector) + 1) > height:
        Matrix = np.pad(Matrix, ((0, (len(vector)+1) - height),(0,0)), 'constant')
        vector = np.insert(vector, 0, 1)
        Matrix = np.column_stack((Matrix, vector))
        return Matrix

    #Pads vector if shorter than matrix and appends it to the list
    elif (len(vector) + 1) < height:
        vector = np.insert(vector, 0, 1)
        vector = np.pad(vector, (0, (height - len(vector))), 'constant')
        Matrix = np.column_stack((Matrix, vector))
        return Matrix
    else:
        vector = np.insert(vector, 0, 1)
        Matrix = np.column_stack((Matrix, vector))
        return Matrix

# Function that outputs the scoring matrix, Data input is flattened list of all characters
def FindMatrix(Data):

    # Matrix holds all words and their counts
    Matrix = np.zeros((1,0), dtype = int)
    #vector holds the current word
    vector = np.array([], dtype=int)
    # index is iterating over the 1-dimensional combined paragraphs vector
    index = 0
    #Defines list of values to skip when searching for words (punctuation)
    punct = {9, 13, 10, 32, 33, 34, 40, 41, 44, 46, 58, 59, 63, 91, 93, 123, 125}

    #Continuing operation until end of paragraph is reached
    while index < len(Data):
        #If the value is a punctuation mark or at the end of the list, stop iterating and append the word to the matrix
        if (Data[index] in punct) or (index == (len(Data)-1)) :
            if not(Data[index] in punct):
                vector = np.append(vector, Data[index])
            if len(vector) > 0:
                Matrix = append(Matrix, vector)
            #Resets the vector for the next word
            vector = np.array([], dtype = int)
            index += 1

        else:
            vector = np.append(vector, Data[index])
            index += 1

    return Matrix

# Function called by the user
def findKeywords(*paragraphs):
    # Defines data as one-dimensional list of characters in ASCII
    DataUn = [CharToASCII[c] for c in " ".join(paragraphs)]
    Data = np.array(DataUn)

    #Gets the counting matrix
    Matrix = FindMatrix(Data)

    #Average number of occurances of word for z-score
    MeanCount = (Matrix[0, :].sum())/Matrix.shape[1]

    #Standard deviation of occurances of word for z-score
    StdCount = np.std(Matrix[0,:])

    #Stores each words' Z-score in list
    ZScores = []
    #Iterates over columns of the matrix
    for index in list(range(Matrix.shape[1])):
        #Calculates z-score and appends it to ZScores matrix
        Z = (Matrix[0, index] - MeanCount)/(StdCount)
        ZScores.append(Z)

    #Making a list of flagged keywords
    Keywords = []

    #Iterates over columns of the matrix
    for index in list(range(Matrix.shape[1])):

        #kwd holds letters individually, to later be compressed into string
        kwd = []

        #Appends word in ASCII to Keywords list if their z-score is greater than 1.5
        if ZScores[index] >= 1.5:
            #Iterates over 2nd row to last row of matrix
            for k in [x + 1 for x in list(range(Matrix.shape[0] - 1 ))]:
                #Appends letters of word to kwd
                kwd.append(chr(Matrix[k, index]))
            word = "".join(chr(int(x)) for x in Matrix[1:, index] if x != 0)
            Keywords.append(word)

    return Keywords
import numpy as np

# Defining dictionary
CharToASCII = {chr(i): ord(chr(i).lower()) for i in range(128)}
ASCIIToChar = {value: chr(value) for value in CharToASCII.values()}

# Function called by the user
def findKeywords(*paragraphs):
    # Defines data as one-dimensional list of characters in ASCII
    DataUn = [CharToASCII[c] for p in paragraphs for c in p]
    Data = np.array(DataUn)

    #Gets the counting matrix
    Matrix = FindMatrix(DataUn)

    #Average number of occurances of word for z-score
    MeanCount = (Matrix[0, :].sum())/Matrix.shape[0]

    #Standard deviation of occurances of word for z-score
    StdCount = np.std(Matrix[0,:])

    #Stores each words' Z-score in list
    ZScores = []
    for index in [x + 1 for x in list(range(Matrix.shape[0]))]:
        Z = (Matrix[0, index] - MeanCount)/(StdCount)
        ZScores.append(Z)

    #Making a list of flagged keywords
    Keywords = []
    for index in [x + 1 for x in list(range(Matrix.shape[0]))]:
        if ZScores[index] >= 2:

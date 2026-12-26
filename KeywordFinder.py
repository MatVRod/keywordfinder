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
    Matrix = FindMatrix(Data)

    #Average number of occurances of word for z-score
    MeanCount = (Matrix[0, :].sum())/Matrix.shape[1]

    #Standard deviation of occurances of word for z-score
    StdCount = np.std(Matrix[0,:])

    #Stores each words' Z-score in list
    ZScores = []
    #Iterates over columns of the matrix
    for index in list(range(Matrix.shape[0])):
        #Calculates z-score and appends it to ZScores matrix
        Z = (Matrix[0, index] - MeanCount)/(StdCount)
        ZScores.append(Z)

    #Making a list of flagged keywords
    Keywords = []

    #Iterates over columns of the matrix
    for index in list(range(Matrix.shape[0])):

        #kwd holds letters individually, to later be compressed into string
        kwd = []

        #Appends word in ASCII to Keywords list if their z-score is greater than 1.5
        if ZScores[index] >= 1.5:
            #Iterates over 2nd row to last row of matrix
            for k in [x + 1 for x in list(range(Matrix.shape[0] - 1 ))]:
                #Appends letters of word to kwd
                kwd.append(ASCIIToChar[Matrix[k, index]])
                word = "".join(kwd)
                Keywords.append(word)

    return Keywords
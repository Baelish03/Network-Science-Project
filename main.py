from read_data import ReadData

if __name__ == "__main__":
    COMMENTS = ReadData("Post01_1k_comments.xlsx", skiprows=7, usecols="B, C, D, H", names=["username", "comment", "timestamp", "likes"])
    CLEAN_COMMENTS = COMMENTS.remove_white_comments()
    print(CLEAN_COMMENTS.df)
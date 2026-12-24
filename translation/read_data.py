import pandas as pd

class ReadData:
    def __init__(
        self,
        filepath: str,
        sheet_name: str | int | None = 0,
        usecols: list[str] | str | None = None,
        names: list[str] | None = None,
        header: int | None = None,
        skiprows: int = 0,
        dtype: dict | None = None):
        """
        Read data from an Excel file and return a pandas DataFrame.
        
        Args:
            filepath: Path to the .xlsx or .xls file
            sheet_name: Sheet name, index (0-based), or None for all sheets
            usecols: Columns to read (names, indices, or Excel letters like 'A,C,E')
            header: Row number to use as column names
            dtype: Dict mapping column names to data types
            
        Returns:
            pd.DataFrame on success, None on failure
        """
        self.df : pd.DataFrame | None
        try:
            self.df = pd.read_excel(
                filepath,
                sheet_name=sheet_name,
                skiprows=skiprows,
                header=header,
                names=names,
                usecols=usecols,
                dtype=dtype
            )
            print("Successfully read ", {len(self.df)}, " rows x ", {len(self.df.columns)}, " columns.")
            #print(self.df)
            return None

        except FileNotFoundError:
            print("File not found: ",{filepath})
        except ValueError as e:
            print("Invalid sheet/column specification: ", {e})
        except Exception as e:
            print("Unexpected error: ", {e})
        return None

    def remove_white_comments(self, column: str = "comment"):
        if self.df is None:
            return self
        n_before = len(self.df)
        text = self.df[column]
        # keep rows that are non-null AND not whitespace-only
        mask = text.notna() & text.astype(str).str.strip().ne("") & text.astype(str).str.strip().ne("[no text: GIF or sticker]")
        self.df = self.df[mask].reset_index(drop=True)
        print("Removed ", {n_before - len(self.df)}, " empty comments.")
        return self

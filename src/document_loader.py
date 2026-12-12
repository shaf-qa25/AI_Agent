# Is file ka kaam PDF se text extract karna hai. Hum PyMuPDF use karenge.


import pymupdf


class DocumentLoader:

    def load_pdf(self, file_path):

        document = pymupdf.open(file_path)

        pages = []

        for page_number, page in enumerate(document):

            text = page.get_text("text")

            if text.strip():
                pages.append({
                    "text": text,
                    "page": page_number + 1
                })

        document.close()

        return pages

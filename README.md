# EGU Review meta-analysis
Code and data for the EGU reviews meta-analysis paper.

#### input_dataset/authors_response_file_list.csv

CSV file that contains the dataset of EGUsphere authors response files. Each row has a filename, EGUsphere URL for the manuscript that the authors response is for, manuscript title, and a URL to that specific authors response file on the EGUsphere server.  

#### mineru_conversion/convert_pdfs.py

Script that takes a list of EGU authors response files, downloads them from the EGU Sphere website and converts them to markdown. The PDFs themselves are temporarily stored on disk during conversion but deleted afterwards.

#### pair_extraction/extract_pairs.py

Takes MinerU-converted markdown files, splits them into a list of blocks (paragraphs, table cells, list items etc) and extracts pairs of comments and replies using the Anthropic Citations API. 

#### comment_reply_tagging/tag_pairs.py

Takes pairs of comments and replies and tags them using any LLM served on an OpenAI compatible API (used Qwen3.6-35B-A3B for the paper)

#### tagged-comment-reply-pairs.zip
Zip file containing the outputs of the tagging script that used Qwen3.6-35B-A3B. There's one JSON file for each author's response file in the dataset. Each JSON file has a list of objects consisting of the following structure:

```
{
  "comment": "<comment text>",
  "reply": "<reply text>",
  "tags": {
   "topic": "<topic category>",
   "nature": "<nature category>",
   "request_types": [
    "<request types>"
   ],
   "specificity": <specificity score>,
   "actionability": <actionability score>,
   "reply_stance": "<reply stance category>" 
  }
 }
```

## Acknowledgements

The EGU Review meta-analysis was done at the Hydroinformatics Lab at Tulane University.

## License

MIT, see [LICENSE](LICENSE).

# This is a small scrit to covert GTF To bd file. Uselful for ModiTraC analyzer.

import gffutils

annotation_path = "gencode.v49.chr_patch_hapl_scaff.basic.annotation.gtf"

db = gffutils.create_db(
    annotation_path,
    dbfn="annotation_basic.db",
    force=True,
    keep_order=True,
    disable_infer_transcripts=True,
    disable_infer_genes=True
)
    
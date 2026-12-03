"""Collect existing Notebook 37 exports; no weather access or score calculation."""
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def collect_saved_verification(result_root, destination, *, include_event_pages=False, assessment=None,
                               separate_extras=False):
    """Merge saved figure PDFs and zip their PNGs/tables, with a file/page index."""
    from pypdf import PdfReader, PdfWriter
    root, destination = Path(result_root).resolve(), Path(destination).resolve()
    if separate_extras and assessment is None:
        raise ValueError('Build or reopen a saved collective assessment before separating the primary report.')
    if not root.is_dir():
        raise ValueError(f'Saved results folder not found: {root}. Mount Drive first.')
    if destination == root or root in destination.parents:
        raise ValueError('Put the collection outside the source result folder.')
    extensions = {'.pdf', '.png', '.csv', '.json', '.xlsx'}
    sources = []
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if any(part.startswith('.') or part in ('checkpoints', 'targets') for part in relative.parts):
            continue
        if not include_event_pages and 'case_scores' in relative.parts:
            continue
        if path.is_file() and path.suffix.lower() in extensions and path.stat().st_size:
            sources.append(path)
    sources.sort(key=lambda path: ('with_combined_union' in path.relative_to(root).parts,
                                   str(path.relative_to(root))))
    if not sources:
        raise ValueError('No saved figures or supporting tables found in this result folder.')
    destination.mkdir(parents=True, exist_ok=True)
    entries = [(path, str(path.relative_to(root)), True) for path in sources]
    if assessment is not None:
        generated_root = Path(assessment['summary_pdf']).parent
        front = [Path(assessment[key]) for key in ('summary_pdf', 'case_pdf') if assessment.get(key) is not None]
        generated = [Path(path) for path in sorted(assessment.get('generated_files', generated_root.rglob('*'))) if Path(path).is_file()
                     and Path(path).suffix.lower() in extensions and not Path(path).name.startswith('.')]
        entries = [(path, 'assessment/'+str(path.relative_to(generated_root)), path in front)
                   for path in [*front, *[path for path in generated if path not in front]]] + entries
    writer = PdfWriter()
    extra_writer = PdfWriter()
    primary = Path(assessment['summary_pdf']).resolve() if assessment else None
    rows, page_count = [], 0
    for path, relative, merge_pdf in entries:
        row = dict(file=relative, bytes=path.stat().st_size, first_page='', pages='', status='saved')
        if path.suffix.lower() == '.pdf' and merge_pdf:
            try:
                reader = PdfReader(path)
                count = len(reader.pages)
                if not count:
                    raise ValueError('PDF has no pages')
                target = extra_writer if separate_extras and path.resolve() != primary else writer
                first = len(target.pages)+1
                target.append(reader, outline_item=relative, import_outline=relative.startswith('assessment/'))
                row.update(first_page=first, pages=count,
                           status='included_in_additional_pdf' if target is extra_writer else 'included_in_pdf')
                if target is writer: page_count += count
            except Exception as error:
                row['status'] = f'pdf_error: {type(error).__name__}: {error}'
        rows.append(row)
    pdf = destination/'notebook37_saved_figures.pdf'
    if page_count:
        temporary = pdf.with_suffix('.tmp.pdf')
        with temporary.open('wb') as stream:
            writer.write(stream)
        if len(PdfReader(temporary).pages) != page_count:
            raise ValueError('Merged PDF page count does not match its index.')
        temporary.replace(pdf)
    else:
        pdf.unlink(missing_ok=True)
    writer.close()
    extra_pdf = destination/'notebook37_additional_diagnostics.pdf'
    if len(extra_writer.pages):
        temporary = extra_pdf.with_suffix('.tmp.pdf')
        with temporary.open('wb') as stream: extra_writer.write(stream)
        temporary.replace(extra_pdf)
    else:
        extra_pdf.unlink(missing_ok=True)
    extra_pages = len(extra_writer.pages)
    extra_writer.close()
    index = destination/'saved_output_index.csv'
    with index.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=['file', 'bytes', 'first_page', 'pages', 'status'])
        out.writeheader(); out.writerows(rows)
    archive = destination/'notebook37_saved_figures_and_tables.zip'
    temporary = archive.with_suffix('.tmp.zip')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=1) as bundle:
        for path, relative, _ in entries:
            bundle.write(path, relative if relative.startswith('assessment/') else 'saved_outputs/'+relative)
        bundle.write(index, index.name)
        if page_count:
            bundle.write(pdf, pdf.name)
        if extra_pdf.is_file(): bundle.write(extra_pdf, extra_pdf.name)
    temporary.replace(archive)
    return dict(pdf=pdf if page_count else None, additional_pdf=extra_pdf if extra_pages else None,
                additional_pages=extra_pages, zip=archive, index=index,
                saved_files=len(rows), pdf_pages=page_count,
                pdf_errors=sum(row['status'].startswith('pdf_error:') for row in rows),
                weather_retrieved=False, scores_recalculated=False,
                saved_value_diagnostics_computed=assessment is not None)

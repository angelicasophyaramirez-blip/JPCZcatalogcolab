"""Reject unfinished ERA5 map chunks instead of reusing them indefinitely."""
import ast
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
path=root/'notebooks/35_imerg_manual_case_review.ipynb'
book=json.loads(path.read_text())
for cell in book['cells']:
    if cell['cell_type']!='code':continue
    source=''.join(cell['source'])
    if 'def load_era5(' not in source:continue
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='load_era5')
    previous=ast.get_source_segment(source,node)
    if 'Cached ERA5 map is incomplete' in previous:continue
    updated=previous.replace('        return result\n    global era5',
        "        if all(name in result and np.isfinite(result[name].values).all() for name in ('divergence','vorticity','u','v','mslp')):\n            return result\n        print('Cached ERA5 map is incomplete; retrying this exact hour only.',flush=True)\n    global era5")
    updated=updated.replace("    temporary = path.with_suffix('.tmp.nc')\n    result.to_netcdf(temporary)",
        "    if not all(np.isfinite(result[name].values).all() for name in ('divergence','vorticity','u','v','mslp')):\n        raise RuntimeError('ERA5 source remains incomplete at this exact hour; previous cache retained, no zero fill.')\n    temporary = path.with_suffix('.tmp.nc')\n    result.to_netcdf(temporary)")
    source=source.replace(previous,updated);compile(source,str(path),'exec');cell['source']=source.splitlines(keepends=True)
path.write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n')
print(path)

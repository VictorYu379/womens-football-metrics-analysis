from pathlib import Path
import json
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parents[1]

def main():
    directory=ROOT/"temp/executed_notebooks"
    directory.mkdir(parents=True,exist_ok=True)
    kernel=ROOT/"temp/kernels/v5-reproduction"
    kernel.mkdir(parents=True,exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],display_name="V5 verification",language="python")))
    manager=KernelSpecManager(kernel_dirs=[str(kernel.parent)])
    reports=[]
    for path in sorted((ROOT/"notebooks").glob("*.ipynb")):
        notebook=nbformat.read(path,as_version=4)
        client=NotebookClient(notebook,timeout=14400,kernel_name="v5-reproduction",resources={"metadata":{"path":str(ROOT)}})
        client.km=client.create_kernel_manager()
        client.km.kernel_spec_manager=manager
        client.execute()
        nbformat.write(notebook,directory/path.name)
        nbformat.write(notebook,path)
        reports.append(dict(notebook=path.name,cells=len(notebook.cells),executed_code_cells=sum(cell.cell_type=="code" for cell in notebook.cells)))
        print(reports[-1],flush=True)
    (ROOT/"evidence/notebook_execution.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

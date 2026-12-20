class SDF:

    def __init__(self):

        self.depth = 0

    def Save_Start_Tag(self,f):

        f.write('<sdf version="1.6">\n<world name="default">\n')

    def Save_End_Tag(self,f):

        f.write('</world>\n</sdf>\n')
